from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import numpy as np

from .train_recurrent_self_play import (
    OvercookedV2Visualizer,
    PilotConfig,
    build_training_config,
    jaxmarl,
)


LOGGER = logging.getLogger("overcookedv2-random-baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a random OvercookedV2 policy.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def run_random_rollouts(
    training_config: dict[str, Any],
    seeds: np.ndarray,
) -> tuple[np.ndarray, Any]:
    env = jaxmarl.make(training_config["ENV_NAME"], **training_config["ENV_KWARGS"])
    action_count = env.action_space(env.agents[0]).n

    def run_episode(key: jax.Array) -> tuple[jax.Array, Any]:
        key, reset_key = jax.random.split(key)
        _, initial_state = env.reset(reset_key)

        def step(carry: tuple[Any, jax.Array], step_key: jax.Array) -> tuple[Any, Any]:
            state, total_reward = carry
            action_key, environment_key = jax.random.split(step_key)
            action_keys = jax.random.split(action_key, env.num_agents)
            action_values = jax.vmap(
                lambda key: jax.random.randint(key, (), 0, action_count)
            )(action_keys)
            actions = {
                agent: action_values[index]
                for index, agent in enumerate(env.agents)
            }
            _, next_state, rewards, _, _ = env.step_env(
                environment_key,
                state,
                actions,
            )
            next_total_reward = total_reward + rewards[env.agents[0]]
            return (next_state, next_total_reward), next_state

        step_keys = jax.random.split(key, env.max_steps)
        final_carry, states = jax.lax.scan(
            step,
            (initial_state, jnp.array(0.0)),
            step_keys,
        )
        state_sequence = jax.tree_util.tree_map(
            lambda initial, sequence: jnp.concatenate(
                (jnp.asarray(initial)[jnp.newaxis, ...], sequence),
                axis=0,
            ),
            initial_state,
            states,
        )
        return final_carry[-1], state_sequence

    rollout_keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds))
    rollout = jax.jit(jax.vmap(run_episode))
    rewards, state_sequences = rollout(rollout_keys)
    rewards.block_until_ready()
    return np.asarray(rewards), state_sequences


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = PilotConfig(
        output_dir=args.output_dir,
        layout=args.layout,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )
    training_config = build_training_config(config)
    seeds = np.arange(args.seed, args.seed + args.episodes, dtype=np.int32)

    started_at = time.perf_counter()
    rewards, state_sequences = run_random_rollouts(training_config, seeds)
    elapsed_seconds = time.perf_counter() - started_at

    representative_index = int(np.argsort(rewards)[len(rewards) // 2])
    representative_states = jax.tree_util.tree_map(
        lambda values: values[representative_index],
        state_sequences,
    )
    visualizer = OvercookedV2Visualizer()
    frames = np.asarray(visualizer.render_sequence(representative_states, None))
    imageio.mimsave(
        args.output_dir / "random_policy_rollout.gif",
        frames[::2] if len(frames) > 120 else frames,
        duration=0.12,
        loop=0,
    )

    with (args.output_dir / "random_baseline.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "seed", "total_reward"])
        for index, (seed, reward) in enumerate(zip(seeds, rewards, strict=True)):
            writer.writerow([index, int(seed), float(reward)])

    summary = {
        "policy": "uniform_random",
        "layout": args.layout,
        "episodes": args.episodes,
        "mean_return": float(np.mean(rewards)),
        "std_return": float(np.std(rewards)),
        "median_return": float(np.median(rewards)),
        "min_return": float(np.min(rewards)),
        "max_return": float(np.max(rewards)),
        "positive_return_rate": float(np.mean(rewards > 0)),
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "python": platform.python_version(),
            "jax": jax.__version__,
            "devices": [str(device) for device in jax.devices()],
        },
        "environment_config": training_config["ENV_KWARGS"],
    }
    (args.output_dir / "random_baseline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    LOGGER.info(
        "Random baseline return %.3f +/- %.3f; positive-return rate %.1f%%",
        summary["mean_return"],
        summary["std_return"],
        100 * summary["positive_return_rate"],
    )


if __name__ == "__main__":
    main()
