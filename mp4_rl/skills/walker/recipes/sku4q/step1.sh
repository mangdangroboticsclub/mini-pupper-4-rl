#!/bin/sh
# The Mini Pupper 4Q's walker, step 1 of 4: resume the 4Q's starting checkpoint (start_rough.sh) on its simulated plant,
# held to its own gait on the commands it already knew while the command ranges widen to 0.20 m/s and 2.0 rad/s.
#
#   sh mp4_rl/skills/walker/recipes/sku4q/step1.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 71, PARENT to the 4Q's starting checkpoint (the last checkpoint of the newest run in
# runs/walker_sku4q_start_rough), ITERS to 1000. Run from the repository root; output in runs/walker_sku4q_step1.
# Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 1024), OUT (the output folder), ANCHOR (default
# the 4Q's starting checkpoint), EXTRA (more flags, appended last; argparse keeps the last value given).
#
# The settings:
# - anchor: the 4Q's starting checkpoint, beta 5 for the whole run, only on commands inside its trained range
#   (0.12 m/s, 1.0 rad/s turning in place, 0.6 rad/s while walking) and not within 2 s of a kick;
# - commands: widened from that range to 0.20 m/s forward, sideways and backward, 2.0 rad/s turning in place and
#   1.0 rad/s while walking, over the first 300 iterations; more turning in place than the default command mix
#   (`--omni-mix spin_up`: forward 25 %, other walks 30 %, turning in place 25 %, standing 10 %, walking and turning
#   10 %);
# - terrain and rewards: narrow flights with 25-45 mm risers (an episode on stairs ends as a success once the robot is off
#   them), foot clearance, stumble, progress and overspeed terms, the heading loop;
# - plant: the 4Q (--robot sku4q: its model, calibration, weighed masses sku4q_masses_424g.json, the joint limits
#   in walk mode), the abductions' stand 12 deg wider, the get-up's self-collision, the whole robot's centre of mass
#   drawn 61-70 mm above the floor, the MD-300 servo model with a 3S supply (10.5-12.6 V) and winding resistance
#   x0.95-1.15 (as start_flat.sh); no lidar;
# - kicks: 0-0.6 m/s every 4-8 s from the start (`--push-*`), 0.6-1.5 m/s every 8-15 s from iteration 300
#   (`--topple-*`, strong enough to knock the robot over);
# - model_<resumed + 300>.pt is kept besides every 50th.
set -eu
SEED=${1:-71}
PARENT=${2:-}
ITERS=${3:-1000}
if [ -z "${ANCHOR:-}" ]; then
  run=$(ls -d runs/walker_sku4q_start_rough/*_start_rough 2>/dev/null | tail -n 1)
  [ -n "$run" ] && ANCHOR=$(ls -v "$run"/model_*.pt | tail -n 1)
  [ -n "${ANCHOR:-}" ] || { echo "no run in runs/walker_sku4q_start_rough: give ANCHOR" >&2; exit 2; }
fi
PARENT=${PARENT:-$ANCHOR}
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.walker.train \
  --resume "$PARENT" --anchor "$ANCHOR" --anchor-mask inrange --anchor-range 0.12 0.12 1.0 0.6 \
  --beta0 5 --beta-hold 100000 --beta-decay 0 --critic-warmup 30 --lr0 1e-4 \
  --terrain narrow --narrow-risers 0.025 0.045 --stair-exit --max-init-level 9 \
  --foot-softness 0.005 0.02 --friction 0.4 1.3 --tilt-limit 1.0 \
  --clearance apex --clearance-weight -2 --stumble -0.5 --progress 2 --overspeed -2 --omni-promote-rel 0.8 \
  --heading-law pi --heading-wz 0.4 --vx-max 0.12 \
  --omni-mix spin_up --cmd-full --cmd-ramp 300 \
  --push-mps 0 0.6 --push-interval 4 8 --topple-mps 0.6 1.5 --topple-interval 8 15 --topple-start-iter 300 \
  --push-fall-grace 2 --anchor-push-mask 2 --save-at 300 \
  --robot sku4q --masses-json sku4q_masses_424g.json --limits --stand-offset-abd 12 \
  --leg-leg-contacts --com-height-mm 61 70 \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-1024}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/walker_sku4q_step1}" --tag step1 ${EXTRA:-}
