#!/bin/sh
# The Mini Pupper 4Q's walker, step 5 (the last): continue step 4 on rough ground, held near step 4's walker over the
# whole command range, as the SKU1's walker was fine-tuned (../sku1/finetune.sh). Its last checkpoint is the 4Q's walker.
#
#   sh mp4_rl/skills/walker/recipes/sku4q/step5.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 211, PARENT to the last checkpoint of the newest run in runs/walker_sku4q_step4 (a checkpoint with its
# run's config.json beside it), ITERS to 1000. Run from the repository root; output in runs/walker_sku4q_step5.
# Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 1024), OUT (the output folder), ANCHOR (default
# PARENT: the walker step 4 made), EXTRA (more flags, appended last; argparse keeps the last value given).
#
# The settings, as step 4 (step4.sh) except, as the SKU1's fine-tune:
# - terrain: rough ground (relief, slopes, steps and boxes) instead of the narrow stairs, robots starting on levels up
#   to 9;
# - the anchor: step 4's walker, held over the whole command range (speeds up to 0.20 m/s, turns up to 2.0 rad/s, the
#   turn while walking up to 1.0 rad/s) at weight 10, so the stair and kick skills step 4 learned are kept;
# - the command shares 0.20 0.25 0.40 0.05 0.10, 40 % fast commands with spins of 1.0-2.0 rad/s, walks held straight
#   (30 %, weight 2.0) and the spin progress term;
# - model_<resumed + 500/1000>.pt are kept besides every 50th.
#
# Export the last checkpoint for the robot: .venv/bin/python -m mp4_rl.common.export <run>/model_<k>.pt
# mp4_rl/skills/walker/policies/sku4q (its meta records the 4Q's calibration and joint limits).
set -eu
SEED=${1:-211}
PARENT=${2:-}
ITERS=${3:-1000}
if [ -z "$PARENT" ]; then
  run=$(ls -d runs/walker_sku4q_step4/*_step4 2>/dev/null | tail -n 1)
  [ -n "$run" ] && PARENT=$(ls -v "$run"/model_*.pt | tail -n 1)
  [ -n "$PARENT" ] || { echo "no run in runs/walker_sku4q_step4: give PARENT" >&2; exit 2; }
fi
ANCHOR=${ANCHOR:-$PARENT}
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.walker.train \
  --resume "$PARENT" --anchor "$ANCHOR" --anchor-mask inrange --anchor-range 0.20 0.20 2.0 1.0 \
  --beta0 10 --beta-hold 100000 --beta-decay 0 --critic-warmup 30 --lr0 1e-4 \
  --terrain rough --max-init-level 9 \
  --foot-softness 0.005 0.02 --friction 0.4 1.3 --tilt-limit 1.0 \
  --clearance apex --clearance-weight -2 --stumble -0.5 --progress 2 --overspeed -2 --omni-promote-rel 0.8 \
  --heading-law pi --heading-wz 0.4 --vx-max 0.12 \
  --omni-mix spin_up --omni-shares 0.20 0.25 0.40 0.05 0.10 --cmd-full --cmd-ramp 0 \
  --cmd-fast-share 0.4 --cmd-fast-wz 1.0 2.0 --yaw-zero-share 0.3 --yaw-hold-weight 2.0 --yaw-hold-std 0.10 \
  --spin-progress-weight 1.0 \
  --push-mps 0 0.6 --push-interval 4 8 --topple-mps 0.6 1.5 --topple-interval 8 15 \
  --push-fall-grace 2 --anchor-push-mask 2 --save-at 500 1000 \
  --robot sku4q --masses-json sku4q_masses_424g.json --limits --stand-offset-abd 12 \
  --leg-leg-contacts --com-height-mm 61 70 \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-1024}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/walker_sku4q_step5}" --tag step5 ${EXTRA:-}
