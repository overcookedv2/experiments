# WeCook: OvercookedV2 Reinforcement Learning

WeCook is a UTS 43008 Reinforcement Learning team project investigating
coordination in the partially observable, multi-recipe OvercookedV2
environment. The current repository contains a feasibility prototype for
recurrent IPPO self-play, random-policy comparison, held-out evaluation,
cross-play analysis, and animated rollouts.

> **Project status:** feasibility prototype, not a completed assessment. The
> final project still requires the team's independently reviewed implementation,
> multi-seed algorithm comparisons, analysis, demonstration, and oral defence.

## Preliminary Evidence

The local `cramped_room_v2` pilot trained for 1,048,576 environment steps on an
Apple Silicon CPU. On 50 fixed held-out episodes it achieved a mean return of
11.20 (standard deviation 16.08), compared with -0.20 (1.99) for a 200-episode
random baseline. The trained policy completed at least one correct delivery in
22 of 50 episodes; the random policy completed none in 200 episodes.

These results establish technical feasibility and an early learning signal.
They do not establish stable task solution because the V2 result currently uses
one training seed and has a median held-out return of zero. See
[the feasibility report](docs/FEASIBILITY_EVIDENCE.md) for the full evidence and
claim boundaries.

![V2 learning curve](results/feasibility/cramped_room_v2_feasibility/aggregate_learning_curve.png)

## Repository Structure

| Path | Purpose | Ownership |
|---|---|---|
| `wecook/` | Training, evaluation, auditing, and analysis scripts | Added for this project |
| `results/feasibility/` | Local pilot metrics, checkpoints, figures, and GIFs | Generated for this project |
| `docs/` | Feasibility evidence and project documentation | Added for this project |
| `JaxMARL/` | Environment, visualizer, wrappers, and IPPO baseline dependency | Third-party upstream code |

The original repository's human-RL datasets, unrelated experiment suite,
generated documentation site, tests for unrelated environments, and non-IPPO
baselines were removed from the current tree because this project does not use
them. Git history and the GitHub fork relationship preserve the upstream
provenance.

## Installation

Python 3.10 is recommended. The tested CPU environment used JAX 0.4.38, Flax
0.10.2, and NumPy 1.26.4.

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
```

If `uv` is unavailable, the equivalent standard `venv` and `pip` workflow also
works.

The JAX installation command may differ for CUDA systems. Follow the official
JAX installation guidance when using a GPU.

## Reproduce the Feasibility Checks

Audit the two environments:

```bash
python -m wecook.audit_environment \
  --output-dir results/runs/environment_audit
```

Train recurrent IPPO self-play on the V2 layout:

```bash
python -m wecook.train_multiseed \
  --output-dir results/runs/cramped_room_v2 \
  --layout cramped_room_v2 \
  --seeds 45 \
  --total-timesteps 1048576 \
  --reward-shaping-horizon 524288 \
  --num-envs 64 \
  --num-steps 128 \
  --update-epochs 2 \
  --num-minibatches 8 \
  --learning-rate 0.0005 \
  --lr-warmup 0.001 \
  --num-eval-episodes 50 \
  --evaluation-seed 20000
```

Run the random baseline:

```bash
python -m wecook.evaluate_random_baseline \
  --output-dir results/runs/cramped_room_v2_random \
  --layout cramped_room_v2 \
  --num-episodes 200 \
  --seed 20000
```

Additional commands for fixed-seed evaluation, cross-play, event auditing, and
aggregate analysis are documented in [`wecook/README.md`](wecook/README.md).

## Upstream Attribution

This repository is a course-focused fork of
[`overcookedv2/experiments`](https://github.com/overcookedv2/experiments) at
tested commit `5ce1707cf31c1c115e6f6ba96db7bc9cc80a850e`. It uses the bundled
[`JaxMARL`](https://github.com/bold-lab-ai/JaxMARL) environment and recurrent
IPPO implementation. We do not claim authorship of the upstream environment,
visualizer, wrappers, or baseline algorithm files.

The JaxMARL files retained under `JaxMARL/` are distributed under the Apache
License 2.0; the original license is preserved at
[`JaxMARL/LICENSE`](JaxMARL/LICENSE). See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the detailed file-level
boundary between upstream material and project additions.

## Academic Integrity

Open-source code is the technical foundation, not the assessed contribution.
Team members are responsible for understanding and defending every submitted
component, clearly citing reused material, documenting modifications, and
following the current subject rules for source code and GenAI use. The scripts
and text currently in this fork began as an AI-assisted feasibility prototype;
they must not be represented as independently authored final assessment work.
