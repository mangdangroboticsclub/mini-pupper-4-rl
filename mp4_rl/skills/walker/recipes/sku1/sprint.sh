#!/bin/sh
# Sprint (experimental): teach the SKU1 walker to run fast on flat ground with the Grid Adaptive command curriculum of
# "Rapid Locomotion via Reinforcement Learning" (Margolis et al., RSS 2022, arXiv:2205.02824; mp4_rl/skills/walker/sprint.py).
# No policy trained by this recipe is shipped: evaluate a run before using it (mp4_rl/skills/walker/SPRINT.md).
#
#   sh mp4_rl/skills/walker/recipes/sku1/sprint.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 310, ITERS to 3000. PARENT defaults to the SKU1 walker (mp4_rl/skills/walker/checkpoints/sku1/walker/
# model_11792.pt) given a wider action scale, which this script makes in OUT/start if it is not there yet:
#
#   .venv/bin/python -m mp4_rl.common.rescale mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt runs/sprint_sku1/start --action-scale 0.25 1.0 1.0
#
# (the same policy; hip and knee may then move 1.0 rad from the stand instead of 0.5: a stride of 116 mm instead of
# 60 mm). Another PARENT (to continue a sprint run) must be in that scale. Run from the repository root; output in
# runs/sprint_sku1. Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 2048), OUT (the output
# folder), ANCHOR (a policy folder, default the shipped SKU1 walker: mp4_rl/skills/walker/policies/sku1), GRID (a
# sprint_grid.json of an earlier run to start the curriculum from), EXTRA (more flags, appended last; argparse keeps
# the last value given).
#
# The settings, as the SKU1 walker's (mp4_rl/skills/walker/recipes/sku1/finetune.sh) except:
# - the sprint: 60 % of the commands are drawn from a grid of forward speed -0.3 to 1.5 m/s (0.1 m/s cells) by yaw
#   rate -3 to 3 rad/s (0.5 rad/s cells), open at the start from -0.2 to 0.3 m/s and -1 to 1 rad/s; a command tracked
#   with mean kernels above 0.8 (speed, width 0.15 m/s) and 0.5 (yaw, width 0.5 rad/s) for at least 3 s after a 1 s
#   settle, without a fall, adds 0.2 to the weight of its cell and the four neighbours. The other 40 % are the
#   walker's mix (walks in every direction, spins, standing), so it stays a walker;
# - flat ground, one 30 m tile (the paper: training on rough ground costs top speed);
# - friction 0.3-2.0 (a smooth floor to carpet) instead of 0.4-1.3;
# - one tier of light kicks (up to 0.4 m/s every 5-10 s) instead of two (the paper trains without kicks);
# - a penalty on the body sinking more than 10 mm below its stand (weight -500 per m^2; the walker's own gait
#   stays above that);
# - the anchor (the shipped walker, weight 5) only inside the walker's own range (0.20 m/s, 2.0 rad/s turning in
#   place, 1.0 rad/s while walking): faster commands train free;
# - the exploration noise raised to at least 0.10 (action units) at the start, entropy coefficient 0.01 (the paper's);
# - no lidar on the hood.
set -eu
SEED=${1:-310}
PARENT=${2:-}
ITERS=${3:-3000}
OUT=${OUT:-runs/sprint_sku1}
PY=${PYTHON:-.venv/bin/python}
ANCHOR=${ANCHOR:-mp4_rl/skills/walker/policies/sku1}
if [ -z "$PARENT" ]; then
  PARENT="$OUT/start/model_11792.pt"
  if [ ! -f "$PARENT" ]; then
    env -u PYTHONPATH PYTHONPATH="$PWD" "$PY" -B -m mp4_rl.common.rescale \
      mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt "$OUT/start" --action-scale 0.25 1.0 1.0
  fi
fi
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "$PY" -B \
  -m mp4_rl.skills.walker.train \
  --resume "$PARENT" --anchor "$ANCHOR" --anchor-mask inrange --anchor-range 0.20 0.20 2.0 1.0 \
  --beta0 5 --beta-hold 100000 --beta-decay 0 --critic-warmup 30 --lr0 1e-4 --entropy-coef 0.01 --std-floor 0.10 \
  --terrain flat --tile 30 \
  --foot-softness 0.005 0.02 --friction 0.3 2.0 --tilt-limit 1.0 \
  --clearance apex --clearance-weight -2 --stumble -0.5 --progress 2 --overspeed -2 \
  --heading-law pi --heading-wz 0.4 --vx-max 0.12 \
  --omni-mix spin_up --omni-shares 0.20 0.25 0.40 0.05 0.10 --cmd-full --cmd-ramp 0 \
  --cmd-fast-share 0.4 --cmd-fast-wz 1.0 2.0 --yaw-zero-share 0.3 --yaw-hold-weight 2.0 --yaw-hold-std 0.10 \
  --spin-progress-weight 1.0 \
  --sprint-share 0.6 --sprint-vx -0.3 1.5 --sprint-wz -3 3 --sprint-bin 0.1 0.5 \
  --sprint-init-vx -0.2 0.3 --sprint-init-wz -1 1 --sprint-thresholds 0.8 0.5 --sprint-std 0.15 0.5 \
  --sprint-settle 1 --sprint-min 3 --sprint-step 0.2 ${GRID:+--sprint-grid "$GRID"} \
  --base-sink -500 --base-sink-margin-mm 10 \
  --push-mps 0 0.4 --push-interval 5 10 --push-fall-grace 2 --anchor-push-mask 2 --save-at 500 1000 2000 \
  --robot sku1 --masses-json sku1_masses_413g.json --limits --stand-offset-abd 12 \
  --leg-leg-contacts --com-height-mm 61 70 \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-2048}" --iters "$ITERS" --seed "$SEED" --out "$OUT" --tag sprint_sku1 ${EXTRA:-}
