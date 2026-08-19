from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import wandb
from flax import serialization

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
JAXMARL_ROOT = ROOT / "JaxMARL"
sys.path.insert(0, str(JAXMARL_ROOT))

import jaxmarl  # noqa: E402
from baselines.IPPO.ippo_rnn_overcooked_v2 import (  # noqa: E402
    ActorCriticRNN,
    ScannedRNN,
    make_train,
)
from jaxmarl.viz.overcooked_v2_visualizer import (  # noqa: E402
    OvercookedV2Visualizer,
)


LOGGER = logging.getLogger("wecook-training")


@dataclass(frozen=True)
class PilotConfig:
    output_dir: Path
    layout: str = "cramped_room"
    total_timesteps: int = 524_288
    reward_shaping_horizon: int = 393_216
    num_envs: int = 64
    num_steps: int = 128
    update_epochs: int = 2
    num_minibatches: int = 8
    learning_rate: float = 0.00025
    lr_warmup: float = 0.05
    max_episode_steps: int = 200
    num_eval_episodes: int = 7
    evaluation_seed: int | None = None
    seed: int = 42


def parse_args() -> PilotConfig:
    parser = argparse.ArgumentParser(description="Train WeCook recurrent IPPO self-play.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--total-timesteps", type=int, default=524_288)
    parser.add_argument("--reward-shaping-horizon", type=int, default=393_216)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00025)
    parser.add_argument("--lr-warmup", type=float, default=0.05)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--num-eval-episodes", type=int, default=7)
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return PilotConfig(
        output_dir=args.output_dir,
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
        seed=args.seed,
    )


def build_training_config(config: PilotConfig) -> dict[str, Any]:
    return {
        "ENV_NAME": "overcooked_v2",
        "ENV_KWARGS": {
            "layout": config.layout,
            "agent_view_size": 2,
            "negative_rewards": True,
            "sample_recipe_on_delivery": True,
            "random_agent_positions": True,
            "max_steps": config.max_episode_steps,
        },
        "LR": config.learning_rate,
        "ANNEAL_LR": True,
        "LR_WARMUP": config.lr_warmup,
        "NUM_ENVS": config.num_envs,
        "NUM_STEPS": config.num_steps,
        "UPDATE_EPOCHS": config.update_epochs,
        "NUM_MINIBATCHES": config.num_minibatches,
        "TOTAL_TIMESTEPS": config.total_timesteps,
        "REW_SHAPING_HORIZON": config.reward_shaping_horizon,
        "FC_DIM_SIZE": 128,
        "GRU_HIDDEN_DIM": 128,
        "CLIP_EPS": 0.2,
        "ENT_COEF": 0.01,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "SCALE_CLIP_EPS": False,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.25,
        "ACTIVATION": "relu",
        "SEED": config.seed,
    }


def flatten_metrics(tree: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    flattened: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            flattened.update(flatten_metrics(value, name))
            continue
        array = np.asarray(value)
        if array.ndim > 1:
            array = array.reshape(array.shape[0], -1).mean(axis=1)
        flattened[name] = array
    return flattened


def save_metrics(metrics: Mapping[str, Any], output_dir: Path) -> dict[str, np.ndarray]:
    flattened = flatten_metrics(metrics)
    row_count = len(next(iter(flattened.values())))
    csv_path = output_dir / "training_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flattened))
        writer.writeheader()
        for index in range(row_count):
            writer.writerow({key: float(value[index]) for key, value in flattened.items()})
    return flattened


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    cumulative = np.cumsum(values, dtype=np.float64)
    totals = cumulative.copy()
    totals[window:] = cumulative[window:] - cumulative[:-window]
    counts = np.minimum(np.arange(1, len(values) + 1), window)
    return totals / counts


def save_learning_curve(metrics: Mapping[str, np.ndarray], output_dir: Path) -> None:
    env_steps = metrics["env_step"]
    episode_return = metrics["returned_episode_returns"]
    window = max(3, min(11, len(episode_return) // 8))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].plot(env_steps, episode_return, color="#9FB8C8", linewidth=1.2, label="Raw")
    axes[0].plot(
        env_steps,
        moving_average(episode_return, window),
        color="#126E82",
        linewidth=2.4,
        label=f"Moving average ({window})",
    )
    axes[0].set_title("PPO Self-Play Learning Curve")
    axes[0].set_xlabel("Environment steps")
    axes[0].set_ylabel("Mean episode return")
    axes[0].legend(frameon=False)

    reward_series = (
        ("original_reward", "Environment reward", "#C74343"),
        ("shaped_reward", "Shaped reward", "#D69E2E"),
        ("combined_reward", "Training reward", "#2F855A"),
    )
    for key, label, color in reward_series:
        if key in metrics:
            axes[1].plot(env_steps, metrics[key], label=label, color=color, linewidth=1.8)
    axes[1].set_title("Reward Signals During Training")
    axes[1].set_xlabel("Environment steps")
    axes[1].set_ylabel("Mean reward per step")
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    fig.savefig(output_dir / "learning_curve.png", dpi=180)
    plt.close(fig)


def run_rollouts(
    params: Any,
    training_config: Mapping[str, Any],
    seeds: np.ndarray,
) -> tuple[np.ndarray, Any]:
    env = jaxmarl.make(training_config["ENV_NAME"], **training_config["ENV_KWARGS"])
    network = ActorCriticRNN(
        env.action_space(env.agents[0]).n,
        config=dict(training_config),
    )

    def run_episode(model_params: Any, key: jax.Array) -> tuple[jax.Array, Any]:
        key, reset_key = jax.random.split(key)
        observations, initial_state = env.reset(reset_key)
        hidden = ScannedRNN.initialize_carry(
            env.num_agents,
            training_config["GRU_HIDDEN_DIM"],
        )
        dones = jnp.zeros((env.num_agents,), dtype=bool)

        def step(carry: tuple[Any, ...], step_key: jax.Array) -> tuple[Any, Any]:
            observations, state, dones, hidden, total_reward = carry
            policy_key, environment_key = jax.random.split(step_key)
            observation_batch = jnp.stack(
                [observations[agent] for agent in env.agents]
            )
            actor_input = (
                observation_batch[jnp.newaxis, :],
                dones[jnp.newaxis, :],
            )
            hidden, policy, _ = network.apply(
                model_params,
                hidden,
                actor_input,
            )
            action_values = policy.sample(seed=policy_key).squeeze(axis=0)
            actions = {
                agent: action_values[index]
                for index, agent in enumerate(env.agents)
            }
            next_observations, next_state, rewards, done, _ = env.step_env(
                environment_key,
                state,
                actions,
            )
            next_dones = jnp.asarray([done[agent] for agent in env.agents])
            next_total_reward = total_reward + rewards[env.agents[0]]
            next_carry = (
                next_observations,
                next_state,
                next_dones,
                hidden,
                next_total_reward,
            )
            return next_carry, next_state

        step_keys = jax.random.split(key, env.max_steps)
        initial_carry = (observations, initial_state, dones, hidden, jnp.array(0.0))
        final_carry, states = jax.lax.scan(step, initial_carry, step_keys)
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
    batched_rollout = jax.jit(jax.vmap(run_episode, in_axes=(None, 0)))
    rewards, state_sequences = batched_rollout(params, rollout_keys)
    rewards.block_until_ready()
    return np.asarray(rewards), state_sequences


def evaluate_and_render(
    params: Any,
    training_config: Mapping[str, Any],
    config: PilotConfig,
) -> list[float]:
    first_evaluation_seed = (
        config.evaluation_seed
        if config.evaluation_seed is not None
        else config.seed + 1_000
    )
    seeds = np.arange(
        first_evaluation_seed,
        first_evaluation_seed + config.num_eval_episodes,
        dtype=np.int32,
    )
    rewards, state_sequences = run_rollouts(params, training_config, seeds)
    representative_index = int(np.argmax(rewards))
    representative_reward = float(rewards[representative_index])
    representative_states = jax.tree_util.tree_map(
        lambda values: values[representative_index],
        state_sequences,
    )
    visualizer = OvercookedV2Visualizer()
    frames = np.asarray(visualizer.render_sequence(representative_states, None))
    frames = frames[::2] if len(frames) > 120 else frames
    imageio.mimsave(
        output_dir := config.output_dir / "trained_policy_rollout.gif",
        frames,
        duration=0.12,
        loop=0,
    )
    LOGGER.info("Saved best held-out rollout (reward %.2f) to %s", representative_reward, output_dir)

    with (config.output_dir / "evaluation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "seed", "total_reward"])
        for index, (seed, reward) in enumerate(zip(seeds, rewards, strict=True)):
            writer.writerow([index, int(seed), float(reward)])
    return rewards.astype(float).tolist()


def save_metadata(
    config: PilotConfig,
    training_config: Mapping[str, Any],
    elapsed_seconds: float,
    evaluation_rewards: list[float],
) -> None:
    metadata = {
        "pilot_config": {**asdict(config), "output_dir": str(config.output_dir)},
        "training_config": training_config,
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "python": platform.python_version(),
            "jax": jax.__version__,
            "devices": [str(device) for device in jax.devices()],
        },
        "evaluation": {
            "episodes": len(evaluation_rewards),
            "mean_return": float(np.mean(evaluation_rewards)),
            "std_return": float(np.std(evaluation_rewards)),
            "median_return": float(np.median(evaluation_rewards)),
            "min_return": float(np.min(evaluation_rewards)),
            "max_return": float(np.max(evaluation_rewards)),
        },
    }
    with (config.output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = parse_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    training_config = build_training_config(config)

    LOGGER.info(
        "Training PPO Self-Play on %s for %s steps",
        config.layout,
        f"{config.total_timesteps:,}",
    )
    started_at = time.perf_counter()
    with wandb.init(mode="disabled"):
        train = jax.jit(make_train(training_config))
        output = train(jax.random.PRNGKey(config.seed))
        jax.block_until_ready(output["metrics"]["env_step"])
    elapsed_seconds = time.perf_counter() - started_at

    train_state = output["runner_state"][0]
    model_path = config.output_dir / "model.msgpack"
    model_path.write_bytes(serialization.to_bytes(train_state.params))
    metrics = save_metrics(output["metrics"], config.output_dir)
    save_learning_curve(metrics, config.output_dir)
    evaluation_rewards = evaluate_and_render(
        train_state.params,
        training_config,
        config,
    )
    save_metadata(config, training_config, elapsed_seconds, evaluation_rewards)
    LOGGER.info(
        "Finished in %.1f seconds; evaluation return %.2f +/- %.2f",
        elapsed_seconds,
        float(np.mean(evaluation_rewards)),
        float(np.std(evaluation_rewards)),
    )


if __name__ == "__main__":
    main()
