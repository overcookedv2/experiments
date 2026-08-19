from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from flax import serialization

from .analyze_results import wilson_interval
from .evaluate_random_baseline import run_random_rollouts
from .train_recurrent_self_play import (
    PilotConfig,
    build_training_config,
    run_rollouts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit correct-delivery events for PPO and Random policies."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", default="cramped_room_v2")
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--evaluation-seed", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--random-episodes", type=int, default=200)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    return parser.parse_args()


def summarize_events(rewards: np.ndarray, state_sequences: Any) -> dict[str, Any]:
    correct_delivery_flags = np.asarray(state_sequences.new_correct_delivery)
    correct_delivery_steps = np.sum(correct_delivery_flags, axis=1)
    episodes_with_delivery = int(np.sum(correct_delivery_steps > 0))
    positive_return_episodes = int(np.sum(rewards > 0))
    delivery_interval = wilson_interval(episodes_with_delivery, len(rewards))
    positive_interval = wilson_interval(positive_return_episodes, len(rewards))
    return {
        "episodes": int(len(rewards)),
        "mean_return": float(np.mean(rewards)),
        "std_return": float(np.std(rewards)),
        "episodes_with_correct_delivery": episodes_with_delivery,
        "correct_delivery_episode_rate": episodes_with_delivery / len(rewards),
        "correct_delivery_episode_rate_wilson_95": [
            float(delivery_interval[0]),
            float(delivery_interval[1]),
        ],
        "total_correct_delivery_steps": int(np.sum(correct_delivery_steps)),
        "max_correct_delivery_steps_in_episode": int(np.max(correct_delivery_steps)),
        "positive_net_return_episodes": positive_return_episodes,
        "positive_net_return_episode_rate": positive_return_episodes / len(rewards),
        "positive_net_return_episode_rate_wilson_95": [
            float(positive_interval[0]),
            float(positive_interval[1]),
        ],
    }


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = PilotConfig(
        output_dir=args.output.parent,
        layout=args.layout,
        max_episode_steps=args.max_episode_steps,
        num_eval_episodes=args.eval_episodes,
        evaluation_seed=args.evaluation_seed,
        seed=args.training_seed,
    )
    training_config = build_training_config(config)

    params = serialization.msgpack_restore(args.model.read_bytes())
    evaluation_seeds = np.arange(
        args.evaluation_seed,
        args.evaluation_seed + args.eval_episodes,
        dtype=np.int32,
    )
    ppo_rewards, ppo_states = run_rollouts(
        params,
        training_config,
        evaluation_seeds,
    )

    random_seeds = np.arange(
        args.evaluation_seed,
        args.evaluation_seed + args.random_episodes,
        dtype=np.int32,
    )
    random_rewards, random_states = run_random_rollouts(
        training_config,
        random_seeds,
    )

    audit = {
        "layout": args.layout,
        "model": str(args.model),
        "training_seed": args.training_seed,
        "evaluation_seed_start": args.evaluation_seed,
        "event_definition": (
            "A correct-delivery episode has at least one transition where the "
            "environment State.new_correct_delivery flag is true."
        ),
        "counting_note": (
            "The state field is boolean, so simultaneous correct deliveries in "
            "one transition count as one correct-delivery step."
        ),
        "ppo": summarize_events(ppo_rewards, ppo_states),
        "random": summarize_events(random_rewards, random_states),
    }
    args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
