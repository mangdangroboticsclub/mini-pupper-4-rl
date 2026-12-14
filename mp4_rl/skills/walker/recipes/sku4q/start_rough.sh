#!/bin/sh
# Train the Mini Pupper 4Q's walker from scratch, stage 2 of 2 of its start: continue start_flat.sh on rough ground,
# with harder kicks. Its last checkpoint is the 4Q's starting checkpoint: step1.sh to step4.sh resume and anchor to it.
#
#   sh mp4_rl/skills/walker/recipes/sku4q/start_rough.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 21, PARENT to the last checkpoint of the newest run in runs/walker_sku4q_start_flat (a checkpoint with
# its run's config.json beside it), ITERS to 3000. Run from the repository root; output in runs/walker_sku4q_start_rough.
# Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 4096), OUT (the output folder), EXTRA (more
# flags, appended last; argparse keeps the last value given).
#
# The settings, as start_flat.sh except:
# - resumed (actor, critic, std, optimizer, iteration), learning rate 1e-3 (adaptive), no critic warm-up, no anchor;
# - terrain: rough ground (relief, slopes, steps and boxes), every robot starting on the easiest level and moving up as
#   it covers its commanded path;
# - kicks: 0-0.6 m/s every 4-8 s, and from iteration 1000 of this run 0.6-1.5 m/s every 8-15 s (strong enough to knock
#   the robot over);
# - model_<resumed + 1000/2000/3000>.pt are kept besides every 50th.
set -eu
SEED=${1:-21}
PARENT=${2:-}
ITERS=${3:-3000}
if [ -z "$PARENT" ]; then
  run=$(ls -d runs/walker_sku4q_start_flat/*_start_flat 2>/dev/null | tail -n 1)
  [ -n "$run" ] && PARENT=$(ls -v "$run"/model_*.pt | tail -n 1)
  [ -n "$PARENT" ] || { echo "no run in runs/walker_sku4q_start_flat: give PARENT" >&2; exit 2; }
fi
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.walker.train \
  --resume "$PARENT" --lr0 1e-3 --critic-warmup 0 --entropy-coef 0.005 \
  --terrain rough --max-init-level 0 \
  --foot-softness 0.005 0.02 --friction 0.4 1.3 --tilt-limit 1.0 \
  --clearance apex --clearance-weight -2 --stumble -0.5 --progress 2 --overspeed -2 --omni-promote-rel 0.8 \
  --heading-law pi --heading-wz 0.4 --vx-max 0.12 --omni-mix default --cmd-ramp 0 \
  --push-mps 0 0.6 --push-interval 4 8 --topple-mps 0.6 1.5 --topple-interval 8 15 --topple-start-iter 1000 \
  --push-fall-grace 2 --save-at 1000 2000 3000 \
  --robot sku4q --masses-json sku4q_masses_424g.json --limits --stand-offset-abd 12 \
  --leg-leg-contacts --com-height-mm 61 70 \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-4096}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/walker_sku4q_start_rough}" \
  --tag start_rough ${EXTRA:-}
