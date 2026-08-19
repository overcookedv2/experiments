from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from flax import serialization

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train_recurrent_self_play import (
    ActorCriticRNN,
    PilotConfig,
    ScannedRNN,
    build_training_config,
    jaxmarl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PPO cross-play pairings.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specifications in SEED=PATH format.",
    )
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--evaluation-seed", type=int, default=10_000)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    return parser.parse_args()


def parse_model_spec(specification: str) -> tuple[int, Path]:
    seed_text, separator, path_text = specification.partition("=")
    if not separator:
        raise ValueError(f"Invalid model specification: {specification}")
    return int(seed_text), Path(path_text)


def make_pairing_evaluator(
    training_config: dict[str, Any],
) -> Callable[[Any, Any, jax.Array], jax.Array]:
    env = jaxmarl.make(training_config["ENV_NAME"], **training_config["ENV_KWARGS"])
    network = ActorCriticRNN(
        env.action_space(env.agents[0]).n,
        config=training_config,
    )

    def choose_action(
        params: Any,
        hidden: jax.Array,
        observation: jax.Array,
        done: jax.Array,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        actor_input = (
            observation[jnp.newaxis, jnp.newaxis, ...],
            done[jnp.newaxis, jnp.newaxis],
        )
        next_hidden, policy, _ = network.apply(params, hidden, actor_input)
        return next_hidden, policy.sample(seed=key).squeeze()

    def run_episode(params_0: Any, params_1: Any, key: jax.Array) -> jax.Array:
        key, reset_key = jax.random.split(key)
        observations, state = env.reset(reset_key)
        hidden_0 = ScannedRNN.initialize_carry(1, training_config["GRU_HIDDEN_DIM"])
        hidden_1 = ScannedRNN.initialize_carry(1, training_config["GRU_HIDDEN_DIM"])
        dones = jnp.zeros((env.num_agents,), dtype=bool)

        def step(carry: tuple[Any, ...], step_key: jax.Array) -> tuple[Any, None]:
            observations, state, dones, hidden_0, hidden_1, total_reward = carry
            policy_key_0, policy_key_1, environment_key = jax.random.split(step_key, 3)
            hidden_0, action_0 = choose_action(
                params_0,
                hidden_0,
                observations[env.agents[0]],
                dones[0],
                policy_key_0,
            )
            hidden_1, action_1 = choose_action(
                params_1,
                hidden_1,
                observations[env.agents[1]],
                dones[1],
                policy_key_1,
            )
            actions = {env.agents[0]: action_0, env.agents[1]: action_1}
            next_observations, next_state, rewards, done, _ = env.step_env(
                environment_key,
                state,
                actions,
            )
            next_dones = jnp.asarray([done[agent] for agent in env.agents])
            next_carry = (
                next_observations,
                next_state,
                next_dones,
                hidden_0,
                hidden_1,
                total_reward + rewards[env.agents[0]],
            )
            return next_carry, None

        step_keys = jax.random.split(key, env.max_steps)
        initial_carry = (
            observations,
            state,
            dones,
            hidden_0,
            hidden_1,
            jnp.array(0.0),
        )
        final_carry, _ = jax.lax.scan(step, initial_carry, step_keys)
        return final_carry[-1]

    return jax.jit(jax.vmap(run_episode, in_axes=(None, None, 0)))


def save_heatmap(matrix: np.ndarray, seeds: list[int], output_path: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    image = axis.imshow(matrix, cmap="YlGnBu", vmin=0)
    axis.set_xticks(range(len(seeds)), labels=seeds)
    axis.set_yticks(range(len(seeds)), labels=seeds)
    axis.set_xlabel("Policy controlling agent 1 (training seed)")
    axis.set_ylabel("Policy controlling agent 0 (training seed)")
    axis.set_title("Cross-Play Mean Episode Return")
    for row in range(len(seeds)):
        for column in range(len(seeds)):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.1f}",
                ha="center",
                va="center",
                color="white" if image.norm(matrix[row, column]) > 0.55 else "black",
            )
    fig.colorbar(image, ax=axis, label="Mean return")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_specs = [parse_model_spec(specification) for specification in args.models]
    seeds = [seed for seed, _ in model_specs]
    params = [serialization.msgpack_restore(path.read_bytes()) for _, path in model_specs]

    config = PilotConfig(
        output_dir=args.output_dir,
        layout=args.layout,
        max_episode_steps=args.max_episode_steps,
        evaluation_seed=args.evaluation_seed,
    )
    training_config = build_training_config(config)
    evaluator = make_pairing_evaluator(training_config)
    episode_seeds = np.arange(
        args.evaluation_seed,
        args.evaluation_seed + args.episodes,
        dtype=np.int32,
    )
    episode_keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(episode_seeds))

    mean_matrix = np.zeros((len(seeds), len(seeds)), dtype=np.float64)
    positive_return_matrix = np.zeros_like(mean_matrix)
    rows = []
    for row, (seed_0, params_0) in enumerate(zip(seeds, params, strict=True)):
        for column, (seed_1, params_1) in enumerate(zip(seeds, params, strict=True)):
            rewards = np.asarray(evaluator(params_0, params_1, episode_keys))
            mean_matrix[row, column] = np.mean(rewards)
            positive_return_matrix[row, column] = np.mean(rewards > 0)
            rows.extend(
                [seed_0, seed_1, index, int(seed), float(reward)]
                for index, (seed, reward) in enumerate(
                    zip(episode_seeds, rewards, strict=True)
                )
            )

    with (args.output_dir / "cross_play_evaluation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["policy_0_seed", "policy_1_seed", "episode", "environment_seed", "return"]
        )
        writer.writerows(rows)

    diagonal_mask = np.eye(len(seeds), dtype=bool)
    self_play_mean = float(np.mean(mean_matrix[diagonal_mask]))
    cross_play_mean = float(np.mean(mean_matrix[~diagonal_mask]))
    summary = {
        "layout": args.layout,
        "training_seeds": seeds,
        "episodes_per_pairing": args.episodes,
        "evaluation_seed_start": args.evaluation_seed,
        "evaluation_seed_end": args.evaluation_seed + args.episodes - 1,
        "mean_return_matrix": mean_matrix.tolist(),
        "positive_return_rate_matrix": positive_return_matrix.tolist(),
        "mean_self_play_return": self_play_mean,
        "mean_cross_play_return": cross_play_mean,
        "self_play_cross_play_gap": self_play_mean - cross_play_mean,
    }
    (args.output_dir / "cross_play_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    save_heatmap(mean_matrix, seeds, args.output_dir / "cross_play_matrix.png")


if __name__ == "__main__":
    main()
