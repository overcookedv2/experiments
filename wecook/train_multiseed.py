from __future__ import annotations

import argparse
import gc
import logging
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import wandb
from flax import serialization

from .train_recurrent_self_play import (
    PilotConfig,
    build_training_config,
    evaluate_and_render,
    make_train,
    save_learning_curve,
    save_metadata,
    save_metrics,
)


LOGGER = logging.getLogger("overcookedv2-multiseed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run independent PPO training seeds.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--total-timesteps", type=int, default=524_288)
    parser.add_argument("--reward-shaping-horizon", type=int, default=393_216)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00025)
    parser.add_argument("--lr-warmup", type=float, default=0.05)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--num-eval-episodes", type=int, default=50)
    parser.add_argument("--evaluation-seed", type=int, default=10_000)
    return parser.parse_args()


def build_pilot_config(args: argparse.Namespace, seed: int, output_dir: Path) -> PilotConfig:
    return PilotConfig(
        output_dir=output_dir,
        layout=args.layout,
        total_timesteps=args.total_timesteps,
        reward_shaping_horizon=args.reward_shaping_horizon,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        learning_rate=args.learning_rate,
        lr_warmup=args.lr_warmup,
        max_episode_steps=args.max_episode_steps,
        num_eval_episodes=args.num_eval_episodes,
        evaluation_seed=args.evaluation_seed,
        seed=seed,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    template = build_pilot_config(args, args.seeds[0], args.output_dir)
    training_config = build_training_config(template)
    train = jax.jit(make_train(training_config))

    with wandb.init(mode="disabled"):
        for seed in args.seeds:
            output_dir = args.output_dir / f"seed_{seed}"
            output_dir.mkdir(parents=True, exist_ok=True)
            config = replace(template, output_dir=output_dir, seed=seed)
            run_training_config = {**training_config, "SEED": seed}

            LOGGER.info(
                "Training seed %d on %s for %s steps",
                seed,
                config.layout,
                f"{config.total_timesteps:,}",
            )
            started_at = time.perf_counter()
            output = train(jax.random.PRNGKey(seed))
            jax.block_until_ready(output["metrics"]["env_step"])
            elapsed_seconds = time.perf_counter() - started_at

            params = output["runner_state"][0].params
            (output_dir / "model.msgpack").write_bytes(serialization.to_bytes(params))
            metrics = save_metrics(output["metrics"], output_dir)
            save_learning_curve(metrics, output_dir)
            evaluation_rewards = evaluate_and_render(
                params,
                run_training_config,
                config,
            )
            save_metadata(
                config,
                run_training_config,
                elapsed_seconds,
                evaluation_rewards,
            )
            LOGGER.info(
                "Seed %d finished in %.1f seconds; return %.2f +/- %.2f",
                seed,
                elapsed_seconds,
                float(np.mean(evaluation_rewards)),
                float(np.std(evaluation_rewards)),
            )
            del params, metrics, evaluation_rewards, output
            gc.collect()


if __name__ == "__main__":
    main()
