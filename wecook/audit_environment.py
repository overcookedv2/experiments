from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .train_recurrent_self_play import OvercookedV2Visualizer, jaxmarl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit OvercookedV2 layouts.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=["cramped_room", "cramped_room_v2"],
    )
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def audit_layout(layout: str, sample_count: int, seed: int) -> tuple[dict[str, Any], Any]:
    environment_kwargs = {
        "layout": layout,
        "agent_view_size": 2,
        "negative_rewards": True,
        "sample_recipe_on_delivery": True,
        "random_agent_positions": True,
        "max_steps": 200,
    }
    env = jaxmarl.make("overcooked_v2", **environment_kwargs)
    keys = jax.random.split(jax.random.PRNGKey(seed), sample_count)
    observations, states = jax.jit(jax.vmap(env.reset))(keys)
    recipes = np.asarray(states.recipe).astype(int)
    x_positions = np.asarray(states.agents.pos.x).astype(int)
    y_positions = np.asarray(states.agents.pos.y).astype(int)

    sampled_positions = []
    for sample_index in range(sample_count):
        sampled_positions.append(
            [
                [int(x_positions[sample_index, agent]), int(y_positions[sample_index, agent])]
                for agent in range(env.num_agents)
            ]
        )
    observation_shapes = {
        agent: list(np.asarray(observations[agent]).shape[1:])
        for agent in env.agents
    }
    evidence = {
        "layout": layout,
        "environment_kwargs": environment_kwargs,
        "grid_size": [int(env.width), int(env.height)],
        "num_agents": int(env.num_agents),
        "num_actions": int(env.action_space(env.agents[0]).n),
        "num_ingredients": int(env.layout.num_ingredients),
        "possible_recipes": np.asarray(env.layout.possible_recipes).astype(int).tolist(),
        "observation_shapes": observation_shapes,
        "sampled_recipe_encodings": recipes.tolist(),
        "unique_sampled_recipe_encodings": sorted(np.unique(recipes).tolist()),
        "sampled_agent_positions": sampled_positions,
        "unique_start_position_pairs": len(
            {tuple(np.asarray(positions).reshape(-1)) for positions in sampled_positions}
        ),
    }
    return evidence, states


def save_montage(
    layouts: list[str],
    state_batches: list[Any],
    output_dir: Path,
    sample_count: int,
) -> None:
    visualizer = OvercookedV2Visualizer()
    rendered_batches = [
        np.asarray(visualizer.render_sequence(states, None)) for states in state_batches
    ]
    fig, axes = plt.subplots(
        len(layouts),
        sample_count,
        figsize=(2.1 * sample_count, 2.15 * len(layouts)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, (layout, frames) in enumerate(zip(layouts, rendered_batches, strict=True)):
        for column, frame in enumerate(frames):
            axes[row, column].imshow(frame)
            axes[row, column].set_title(
                layout if column == 0 else f"Reset {column + 1}",
                fontsize=9,
            )
            axes[row, column].axis("off")
    fig.savefig(output_dir / "environment_start_states.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audits = []
    state_batches = []
    for index, layout in enumerate(args.layouts):
        evidence, states = audit_layout(
            layout,
            args.samples,
            args.seed + index * 10_000,
        )
        audits.append(evidence)
        state_batches.append(states)
    save_montage(args.layouts, state_batches, args.output_dir, args.samples)
    (args.output_dir / "environment_audit.json").write_text(
        json.dumps({"environments": audits}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
