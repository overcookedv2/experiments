# WeCook Project Tools

This package contains project-specific feasibility code layered on top of the
bundled JaxMARL OvercookedV2 environment and recurrent IPPO baseline. Run all
commands from the repository root with `python -m` so package imports resolve
consistently.

## Script Index

| Module | Purpose |
|---|---|
| `train_recurrent_self_play` | Train one recurrent IPPO self-play policy and save metrics, checkpoint, evaluation, curve, and GIF |
| `train_multiseed` | Train independent seeds sequentially while reusing one JIT compilation |
| `evaluate_policy` | Evaluate a saved model on fixed held-out seeds |
| `evaluate_random_baseline` | Generate the uniform-random control, summary, CSV, and GIF |
| `evaluate_cross_play` | Evaluate all pairings of independently trained policies |
| `audit_environment` | Verify layout, recipe, observation, and randomized-start properties |
| `audit_deliveries` | Compare correct-delivery events for a trained policy and Random |
| `analyze_results` | Aggregate multiple seeds and create summary plots |

## V2 Training

```bash
python -m wecook.train_multiseed \
  --output-dir results/runs/cramped_room_v2 \
  --layout cramped_room_v2 \
  --seeds 45 \
  --total-timesteps 1048576 \
  --reward-shaping-horizon 524288 \
  --num-envs 64 --num-steps 128 \
  --update-epochs 2 --num-minibatches 8 \
  --learning-rate 0.0005 --lr-warmup 0.001 \
  --num-eval-episodes 50 --evaluation-seed 20000
```

## Fixed-Seed Evaluation

```bash
python -m wecook.evaluate_policy \
  --model results/runs/cramped_room_v2/seed_45/model.msgpack \
  --output-dir results/runs/cramped_room_v2/seed_45 \
  --layout cramped_room_v2 \
  --num-eval-episodes 50 \
  --evaluation-seed 20000 \
  --seed 45
```

## Random Baseline

```bash
python -m wecook.evaluate_random_baseline \
  --output-dir results/runs/cramped_room_v2_random \
  --layout cramped_room_v2 \
  --num-episodes 200 \
  --seed 20000
```

## Delivery Audit

```bash
python -m wecook.audit_deliveries \
  --model results/runs/cramped_room_v2/seed_45/model.msgpack \
  --output results/runs/cramped_room_v2/delivery_event_audit.json \
  --layout cramped_room_v2 \
  --training-seed 45 \
  --evaluation-seed 20000 \
  --eval-episodes 50 \
  --random-episodes 200
```

## Classic-Layout Cross-Play

The classic `cramped_room` layout is retained as pipeline validation, not as the
main multi-recipe V2 result.

```bash
python -m wecook.evaluate_cross_play \
  --output-dir results/runs/cramped_room_cross_play \
  --models \
    42=results/feasibility/cramped_room_ppo_sp/model.msgpack \
    43=results/feasibility/cramped_room_additional_seeds/seed_43/model.msgpack \
    44=results/feasibility/cramped_room_additional_seeds/seed_44/model.msgpack \
  --layout cramped_room \
  --episodes 50 \
  --evaluation-seed 10000
```

## Interpretation Boundary

The current V2 output is an early-signal run with one training seed. It supports
the claims that the pipeline runs locally and that recurrent IPPO can learn
correct-delivery behaviour above Random. It does not establish stable solution,
general zero-shot coordination, or replication of the paper-scale result.
