# OvercookedV2 Project Feasibility Evidence

Date: 17 August 2026

> Internal decision-support document only. This is not assessment submission
> code or report text. The course brief prohibits GenAI-generated final code and
> reports. Team members must independently implement, verify, explain, and
> declare any permitted GenAI use.

## Current Decision

**GO, with bounded scope.** The official environment runs locally, recurrent
IPPO (PPO self-play with shared parameters) learns the simple cooperative task
across three independent seeds, substantially outperforms Random, produces valid
GIFs, and coordinates in Cross-Play. A separate compute-limited run also shows a
clear early learning signal on the actual multi-recipe `cramped_room_v2` layout.

The recommended project scope is **Cramped Room V2**, not a harder 30M-step
zero-shot coordination layout. The classic `cramped_room` experiment should be
presented only as pipeline validation.

## Evidence Summary

| Question | Evidence | Result |
|---|---|---|
| Is the topic allowed? | Course brief permits a custom Gym/equivalent RL environment and accepts a built-in third-party graphical environment as the GUI. | Yes |
| Is there an authoritative implementation? | ICLR 2025 paper plus the authors' official experiment repository. | Yes |
| Does it run locally without screen scraping? | Official JAX environment, structured observations, direct actions, CPU-only Apple Silicon run. | Yes |
| Does PPO learn rather than merely animate? | Three independent 524,288-step learning curves. | Yes |
| Is performance above chance? | 150 PPO evaluation episodes versus 200 Random episodes. | Yes |
| Does it depend on one lucky training seed? | Seeds 42, 43, and 44 all reached return 10. | No |
| Does it only cooperate with its original copy? | A 3 x 3 matrix with 450 pairing episodes. | No on the simple layout |
| Is genuine V2 functionality present? | Environment audit reads two ingredients, four recipes, a recipe indicator, partial observations, and randomized starts. | Yes |
| Does PPO show an early learning signal on genuine V2? | One 1,048,576-step run, held-out evaluation, Random control, and recipe-conditioned curves. | Yes |
| Is full paper-scale V2 performance reproduced? | Official scale is 10M steps and 10 seeds; the local V2 run is only 1.05M steps and one seed. | No |

## Local Experimental Setup

- Environment engine: `overcooked_v2`
- Sanity-check layout: `cramped_room`
- Algorithm: recurrent IPPO/PPO Self-Play with shared parameters
- Observation: structured `4 x 5 x 30` tensor per agent on `cramped_room`, and
  `4 x 5 x 34` on `cramped_room_v2`
- Actions: six discrete environment actions
- Partial view radius: 2
- Randomized starting positions: enabled
- Negative wrong-delivery rewards: enabled
- Episode horizon: 200
- Training per seed: 524,288 environment steps
- Held-out evaluation: seeds 10000-10049 for every trained policy
- Runtime: Python 3.10.20, JAX 0.4.38, Flax 0.10.2, CPU only
- Source commit: `5ce1707cf31c1c115e6f6ba96db7bc9cc80a850e`

## Classic Layout Results

| Training seed | First step with return >= 10 | Last-8 training return | Held-out mean return | Positive-return episode rate |
|---:|---:|---:|---:|---:|
| 42 | 212,992 | 14.49 | 15.20 | 62% |
| 43 | 237,568 | 12.41 | 10.00 | 48% |
| 44 | 229,376 | 15.73 | 14.00 | 58% |

Across training seeds:

- Last-eight-update return: **14.21 +/- 1.37**.
- Held-out mean return: **13.07 +/- 2.22** across seed means.
- Every seed reached return 10 within 237,568 environment steps.
- Random policy: **0.10 +/- 1.41**, with **1/200 (0.5%)** positive-return episodes.
- The weakest PPO positive-return-rate interval was 34.8%-61.5% (Wilson 95%);
  Random was 0.09%-2.78%. These are episode-level descriptive intervals, not
  inference over a large population of training seeds.

The learning curves show a shared transition from near-zero return to sustained
positive return after roughly 200k steps. This supports learned behavior rather
than a selected successful animation.

## Cross-Play Evidence

Each cell below was evaluated for 50 episodes using the same environment seeds.
Rows identify the policy controlling agent 0 and columns identify agent 1.

| Agent 0 / Agent 1 | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| Seed 42 | 14.8 | 11.6 | 18.4 |
| Seed 43 | 14.0 | 8.8 | 17.2 |
| Seed 44 | 16.0 | 12.0 | 16.0 |

- Mean diagonal Self-Play return: **13.20**.
- Mean off-diagonal Cross-Play return: **14.87**.
- SP-XP gap: **-1.67**; there is no observed Cross-Play penalty on this layout.
- The separate Self-Play evaluator produced 13.07 across seeds, close to the
  Cross-Play evaluator's diagonal value of 13.20.

This is useful pipeline evidence, but it is not a general zero-shot coordination
claim. The ICLR paper also identifies classic Cramped Room as a setting where
independently trained policies can coordinate relatively easily.

## Genuine OvercookedV2 Evidence

The executable environment audit distinguishes the two layouts:

| Property | `cramped_room` | `cramped_room_v2` |
|---|---:|---:|
| Ingredients | 1 | 2 |
| Possible recipes | 1 | 4 |
| Observation channels | 30 | 34 |
| Recipe indicator | No | Yes |
| Randomized agent positions | Yes | Yes |

### V2 Early-Signal Run

The genuine `cramped_room_v2` pilot used training seed 45, 1,048,576 steps,
reward shaping annealed over 524,288 steps, and 50 held-out evaluation episodes
with seeds 20000-20049. It ran for 1,282.8 seconds (21.4 minutes) on CPU.

- The training return first reached 10 at **532,480 steps**.
- Last-eight-update return was **12.47**; peak return was **16.43**.
- Held-out return was **11.20 +/- 16.08**. The environment's event flag records
  at least one correct delivery in **22/50 (44%)** episodes (Wilson 95%:
  **31.2%-57.7%**), comprising 31 correct-delivery steps in total. Of these,
  **19/50 (38%)** retained a positive net return after penalties.
- Random achieved **-0.20 +/- 1.99**, with **0/200** correct-delivery episodes
  and **0/200** positive-net-return episodes (Wilson upper bound: **1.88%**).
  Its minimum return of -20 indicates at least one wrong delivery.
- Last-eight-update recipe-conditioned returns were **27.14** for 3 onions,
  **10.00** for 2 onions and 1 broccoli, **11.27** for 1 onion and 2 broccoli,
  and **11.54** for 3 broccoli.

The policy therefore learned positive behavior across all four recipe types,
not only the easiest recipe. This is evidence of local learnability and a usable
experimental pipeline. It is not an official-result replication: it uses one
seed and about 10.5% of the paper's per-seed training budget.

## External Triangulation

- [OvercookedV2 was published at ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9d521f48cd3a9b218290a274af16905a-Abstract-Conference.html).
  The paper introduces partial observability, asymmetric information,
  stochasticity, multiple ingredients, and recipe-conditioned coordination.
- The [official paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/9d521f48cd3a9b218290a274af16905a-Paper-Conference.pdf)
  reports positive learning curves for Cramped Room V2, using 10M steps and
  mean/standard deviation across 10 seeds.
- The [authors' official experiment repository](https://github.com/overcookedv2/experiments)
  provides Self-Play, State Augmentation, Other-Play, and FCP commands, normally
  with 10 seeds.
- [JaxMARL](https://github.com/bold-lab-ai/JaxMARL) provides the JAX-native multi-agent
  API and IPPO baseline used by this pilot.

## Compute Feasibility

Seeds 43 and 44 took 738.5 and 719.9 seconds for 524,288 steps, respectively,
or about 12.2 minutes per seed on Apple Silicon CPU. The V2 pilot took 21.4
minutes for 1,048,576 steps.

A linear projection from the measured V2 pilot is roughly **3.4 hours for 10M
steps per seed**, or **34 hours for ten serial seeds**. This estimate is only for
planning: the official configuration uses more environments and optimization
epochs, so its actual runtime need not scale identically. Three to five seeds at
a justified reduced budget are practical; a full ten-seed paper-scale run should
start early or use parallel/accelerated compute.

## Recommended Full Project

Use the following bounded question:

> How much do recurrence and reward shaping improve sample efficiency and
> coordination robustness for IPPO agents in partially observable Cramped Room V2?

Minimum defensible experiment:

1. Random baseline.
2. Feed-forward IPPO/PPO baseline.
3. Recurrent IPPO/PPO main model.
4. At least three independent training seeds, preferably five.
5. Fixed held-out evaluation seeds and at least 100 episodes per policy.
6. Overall return, correct-delivery rate, positive-net-return rate,
   wrong-delivery rate, per-recipe return, learning AUC/sample efficiency, and
   SP-XP gap.
7. Learning curves with mean and uncertainty, a Cross-Play matrix, and clearly
   labelled successful and failure GIFs.

Do not claim that Self-Play solves zero-shot coordination. That claim requires
Cross-Play against independently trained policies or evaluation with humans/new
partners. Do not claim paper replication unless the official training scale and
multi-seed protocol are followed.

## Artifact Index

- [V2 aggregate learning curve](../results/feasibility/cramped_room_v2_feasibility/aggregate_learning_curve.png)
- [V2 recipe-conditioned curves](../results/feasibility/cramped_room_v2_feasibility/recipe_learning_curves.png)
- [V2 PPO versus Random evaluation](../results/feasibility/cramped_room_v2_feasibility/evaluation_comparison.png)
- [V2 feasibility statistics](../results/feasibility/cramped_room_v2_feasibility/feasibility_summary.json)
- [V2 correct-delivery event audit](../results/feasibility/cramped_room_v2_feasibility/delivery_event_audit.json)
- [V2 held-out rollout GIF](../results/feasibility/cramped_room_v2_early_signal/seed_45/trained_policy_rollout.gif)
- [Aggregate learning curve](../results/feasibility/cramped_room_feasibility/aggregate_learning_curve.png)
- [PPO versus Random evaluation](../results/feasibility/cramped_room_feasibility/evaluation_comparison.png)
- [Classic-layout feasibility statistics](../results/feasibility/cramped_room_feasibility/feasibility_summary.json)
- [Cross-Play matrix](../results/feasibility/cramped_room_cross_play/cross_play_matrix.png)
- [Cross-Play statistics](../results/feasibility/cramped_room_cross_play/cross_play_summary.json)
- [Environment comparison montage](../results/feasibility/environment_audit/environment_start_states.png)
- [Environment audit data](../results/feasibility/environment_audit/environment_audit.json)
- [Seed 42 best held-out GIF](../results/feasibility/cramped_room_ppo_sp/trained_policy_rollout.gif)
- [Seed 43 best held-out GIF](../results/feasibility/cramped_room_additional_seeds/seed_43/trained_policy_rollout.gif)
- [Seed 44 best held-out GIF](../results/feasibility/cramped_room_additional_seeds/seed_44/trained_policy_rollout.gif)
- [Pinned runtime package snapshot](../results/feasibility/runtime_environment.txt)
- [Artifact SHA-256 manifest](../results/feasibility/SHA256SUMS.txt)
- [Reproduction notes](../wecook/README.md)
