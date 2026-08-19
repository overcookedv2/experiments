from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from flax import serialization

from .train_recurrent_self_play import (
    PilotConfig,
    build_training_config,
    evaluate_and_render,
)


LOGGER = logging.getLogger("overcookedv2-evaluation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved WeCook PPO model.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--num-eval-episodes", type=int, default=7)
    parser.add_argument("--evaluation-seed", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = PilotConfig(
        output_dir=args.output_dir,
        layout=args.layout,
        max_episode_steps=args.max_episode_steps,
        num_eval_episodes=args.num_eval_episodes,
        evaluation_seed=args.evaluation_seed,
        seed=args.seed,
    )
    training_config = build_training_config(config)
    params = serialization.msgpack_restore(args.model.read_bytes())
    rewards = evaluate_and_render(params, training_config, config)

    summary = {
        "model": str(args.model),
        "layout": args.layout,
        "training_seed": args.seed,
        "evaluation_seed_start": args.evaluation_seed,
        "evaluation_seed_end": args.evaluation_seed + len(rewards) - 1,
        "episodes": len(rewards),
        "mean_return": float(np.mean(rewards)),
        "std_return": float(np.std(rewards)),
        "median_return": float(np.median(rewards)),
        "min_return": float(np.min(rewards)),
        "max_return": float(np.max(rewards)),
    }
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    run_summary_path = args.output_dir / "run_summary.json"
    if run_summary_path.exists():
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        run_summary["pilot_config"]["evaluation_seed"] = args.evaluation_seed
        run_summary["evaluation"] = {
            key: value
            for key, value in summary.items()
            if key
            in {
                "episodes",
                "mean_return",
                "std_return",
                "median_return",
                "min_return",
                "max_return",
                "evaluation_seed_start",
                "evaluation_seed_end",
            }
        }
        run_summary_path.write_text(
            json.dumps(run_summary, indent=2),
            encoding="utf-8",
        )
    LOGGER.info(
        "Evaluation return %.2f +/- %.2f",
        summary["mean_return"],
        summary["std_return"],
    )


if __name__ == "__main__":
    main()
