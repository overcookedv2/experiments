from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate OvercookedV2 pilot evidence.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trained-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--random-baseline", type=Path, required=True)
    parser.add_argument("--layout", required=True)
    return parser.parse_args()


def read_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return {
        key: np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        for key in rows[0]
    }


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 0.0
    proportion = successes / trials
    denominator = 1 + z**2 / trials
    center = (proportion + z**2 / (2 * trials)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials + z**2 / (4 * trials**2)
        )
        / denominator
    )
    return center - half_width, center + half_width


def infer_seed(run_dir: Path) -> int:
    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return int(summary["pilot_config"]["seed"])
    evaluation_summary_path = run_dir / "evaluation_summary.json"
    if evaluation_summary_path.exists():
        summary = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
        if "training_seed" in summary:
            return int(summary["training_seed"])
    evaluation = read_numeric_csv(run_dir / "evaluation.csv")
    return int(evaluation["seed"][0] - 1_000)


def summarize_training(metrics: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    returns = metrics["returned_episode_returns"]
    env_steps = metrics["env_step"]
    tail_size = min(8, len(returns))
    threshold_indices = np.flatnonzero(returns >= 10.0)
    return {
        "seed": seed,
        "updates": int(len(returns)),
        "final_return": float(returns[-1]),
        "last_8_mean_return": float(np.mean(returns[-tail_size:])),
        "peak_return": float(np.max(returns)),
        "peak_step": int(env_steps[int(np.argmax(returns))]),
        "first_step_at_or_above_10": (
            int(env_steps[threshold_indices[0]]) if len(threshold_indices) else None
        ),
    }


def summarize_evaluation(rewards: np.ndarray, seed: int) -> dict[str, Any]:
    positive_returns = int(np.sum(rewards > 0))
    interval = wilson_interval(positive_returns, len(rewards))
    return {
        "seed": seed,
        "episodes": int(len(rewards)),
        "mean_return": float(np.mean(rewards)),
        "std_return": float(np.std(rewards)),
        "median_return": float(np.median(rewards)),
        "min_return": float(np.min(rewards)),
        "max_return": float(np.max(rewards)),
        "positive_return_rate": positive_returns / len(rewards),
        "positive_return_rate_wilson_95": [float(interval[0]), float(interval[1])],
    }


def save_aggregate_learning_curve(
    runs: list[tuple[int, dict[str, np.ndarray]]],
    output_dir: Path,
) -> None:
    reference_steps = runs[0][1]["env_step"]
    for seed, metrics in runs[1:]:
        if not np.array_equal(reference_steps, metrics["env_step"]):
            raise ValueError(f"Training steps for seed {seed} do not align")
    returns = np.stack([metrics["returned_episode_returns"] for _, metrics in runs])
    mean_return = np.mean(returns, axis=0)
    std_return = np.std(returns, axis=0)

    fig, axis = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    colors = ["#126E82", "#C74343", "#D69E2E", "#5B4B8A"]
    if len(runs) == 1:
        axis.plot(
            reference_steps,
            mean_return,
            color="#172A3A",
            linewidth=2.5,
            label=f"Seed {runs[0][0]}",
        )
    else:
        for (seed, _), values, color in zip(runs, returns, colors, strict=False):
            axis.plot(
                reference_steps,
                values,
                alpha=0.35,
                linewidth=1.0,
                color=color,
                label=f"Seed {seed}",
            )
        axis.plot(
            reference_steps,
            mean_return,
            color="#172A3A",
            linewidth=2.5,
            label="Across-seed mean",
        )
        axis.fill_between(
            reference_steps,
            mean_return - std_return,
            mean_return + std_return,
            color="#6B8798",
            alpha=0.22,
            label="Across-seed +/- 1 std",
        )
    axis.axhline(0, color="#777777", linewidth=0.8)
    axis.set_title("PPO Self-Play: Independent Training Seeds")
    axis.set_xlabel("Environment steps")
    axis.set_ylabel("Mean episode return")
    axis.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, ncol=2)
    fig.savefig(output_dir / "aggregate_learning_curve.png", dpi=180)
    plt.close(fig)

    with (output_dir / "aggregate_training_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["env_step", "mean_return", "std_return"])
        writer.writerows(zip(reference_steps, mean_return, std_return, strict=True))


def save_evaluation_plot(
    evaluations: list[tuple[int, np.ndarray]],
    random_rewards: np.ndarray,
    output_dir: Path,
) -> None:
    labels = [f"PPO seed {seed}" for seed, _ in evaluations] + ["Random"]
    values = [rewards for _, rewards in evaluations] + [random_rewards]
    colors = ["#126E82", "#C74343", "#D69E2E", "#777777"]
    fig, axis = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    box = axis.boxplot(values, tick_labels=labels, patch_artist=True, showmeans=True)
    for patch, color in zip(box["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.62)
    axis.set_title("Held-Out Evaluation: PPO Self-Play vs Random")
    axis.set_ylabel("Episode return")
    axis.grid(axis="y", alpha=0.2)
    fig.savefig(output_dir / "evaluation_comparison.png", dpi=180)
    plt.close(fig)


def summarize_and_plot_recipes(
    runs: list[tuple[int, dict[str, np.ndarray]]],
    output_dir: Path,
) -> dict[str, dict[str, float]]:
    recipe_prefix = "returned_episode_recipe_returns."
    recipe_keys = sorted(
        key for key in runs[0][1] if key.startswith(recipe_prefix)
    )
    if len(recipe_keys) <= 1:
        return {}

    recipe_summary = {}
    fig, axis = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    colors = ["#126E82", "#C74343", "#D69E2E", "#5B4B8A"]
    recipe_names = {
        "0,0,0": "3 onions",
        "0,0,1": "2 onions, 1 broccoli",
        "0,1,1": "1 onion, 2 broccoli",
        "1,1,1": "3 broccoli",
    }
    env_steps = runs[0][1]["env_step"]
    for key, color in zip(recipe_keys, colors, strict=False):
        values = np.stack([metrics[key] for _, metrics in runs])
        mean_values = np.mean(values, axis=0)
        recipe_indices = key.removeprefix(recipe_prefix).replace("_", ",")
        label = recipe_names.get(recipe_indices, recipe_indices)
        axis.plot(env_steps, mean_values, color=color, linewidth=1.8, label=label)
        tail_size = min(8, len(mean_values))
        recipe_summary[label] = {
            "last_8_mean_return": float(np.mean(mean_values[-tail_size:])),
            "peak_return": float(np.max(mean_values)),
        }
    axis.set_title("Recipe-Conditioned Training Return")
    axis.set_xlabel("Environment steps")
    axis.set_ylabel("Mean episode return")
    axis.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    axis.grid(alpha=0.2)
    axis.legend(title="Recipe", frameon=False, ncol=2)
    fig.savefig(output_dir / "recipe_learning_curves.png", dpi=180)
    plt.close(fig)
    return recipe_summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_runs: list[tuple[int, dict[str, np.ndarray]]] = []
    evaluations: list[tuple[int, np.ndarray]] = []
    training_summaries = []
    evaluation_summaries = []
    for run_dir in args.trained_runs:
        seed = infer_seed(run_dir)
        metrics = read_numeric_csv(run_dir / "training_metrics.csv")
        evaluation = read_numeric_csv(run_dir / "evaluation.csv")["total_reward"]
        training_runs.append((seed, metrics))
        evaluations.append((seed, evaluation))
        training_summaries.append(summarize_training(metrics, seed))
        evaluation_summaries.append(summarize_evaluation(evaluation, seed))

    training_runs.sort(key=lambda item: item[0])
    evaluations.sort(key=lambda item: item[0])
    training_summaries.sort(key=lambda item: item["seed"])
    evaluation_summaries.sort(key=lambda item: item["seed"])
    random_rewards = read_numeric_csv(args.random_baseline)["total_reward"]
    random_summary = summarize_evaluation(random_rewards, seed=-1)

    save_aggregate_learning_curve(training_runs, args.output_dir)
    save_evaluation_plot(evaluations, random_rewards, args.output_dir)
    recipe_summary = summarize_and_plot_recipes(training_runs, args.output_dir)

    seed_means = np.asarray([item["mean_return"] for item in evaluation_summaries])
    tail_means = np.asarray(
        [item["last_8_mean_return"] for item in training_summaries]
    )
    summary = {
        "layout": args.layout,
        "training_seed_count": len(training_runs),
        "training": training_summaries,
        "evaluation": evaluation_summaries,
        "across_seed_evaluation": {
            "mean_of_seed_means": float(np.mean(seed_means)),
            "std_of_seed_means": float(np.std(seed_means)),
            "min_seed_mean": float(np.min(seed_means)),
            "all_seed_positive_return_rates_above_random": all(
                item["positive_return_rate"]
                > random_summary["positive_return_rate"]
                for item in evaluation_summaries
            ),
        },
        "across_seed_training": {
            "mean_last_8_return": float(np.mean(tail_means)),
            "std_last_8_return": float(np.std(tail_means)),
            "all_seeds_reached_return_10": all(
                item["first_step_at_or_above_10"] is not None
                for item in training_summaries
            ),
        },
        "random_baseline": random_summary,
        "recipe_conditioned_training": recipe_summary,
        "descriptive_return_gap": float(np.mean(seed_means) - np.mean(random_rewards)),
    }
    (args.output_dir / "feasibility_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
