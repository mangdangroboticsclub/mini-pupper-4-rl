#!/bin/sh
# Fine-tune the Mini Pupper 4Q's get-up: resume its starting checkpoint (start.sh) with the settings of the SKU1's get-up
# fine-tune (../sku1/finetune.sh) on the 4Q's plant. Its last checkpoint is the 4Q's get-up.
#
#   sh mp4_rl/skills/getup/recipes/sku4q/finetune.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 71, PARENT to the last checkpoint of the newest run in runs/getup_sku4q_start, ITERS to 1000. Run
# from the repository root; output in runs/getup_sku4q. Environment: PYTHON (default .venv/bin/python), ENVS (robots,
# default 1536), OUT (the output folder), EXTRA (more flags, appended last; argparse keeps the last value given).
#
# The settings, as the SKU1's (../sku1/finetune.sh) except the plant and the load on top:
# - starts: crouched, partly fallen, on a side, nose down, on the back and with random joints (5/5/25/15/40/10 %),
#   a fifth of the episodes from a mid-fall; 8 s episodes, a 4 s phase clock, an episode ends once the robot is up;
# - the action band 90/180/180 deg (abduction, hip, knee) inside the 4Q's joint limits, a target filter of 0.75;
# - costs on the action rate and joint speed, the smoothness loss (`--caps-*`: temporal 2, spatial 40, observation
#   noise 0.05);
# - terrain: half the columns flat, half rough ground (relief on a 2 cm grid, slopes, boxes) and the printed four- and
#   eight-step stairs (four columns each);
# - no load on top (the 4Q is trained bare: its media carrier and camera are optional); the whole robot's centre of mass
#   drawn 61-70 mm above the floor;
# - plant: the 4Q (--robot sku4q: its model, calibration, joint limits and weighed masses sku4q_masses_424g.json), its
#   head as a collision box on the body (--display-collision), the MD-300 servo model with a 3S supply (10.5-12.6 V)
#   and winding resistance x0.95-1.15;
# - PPO: learning rate 1e-5 to at most 5e-5, the critic warmed up for 30 iterations; the policy's std is the checkpoint's
#   own (--init-std only sets a fresh actor's), clamped to 0.06-0.3 when sampling.
#
# Export the last checkpoint for the robot: .venv/bin/python -m mp4_rl.common.export <run>/model_<k>.pt
# mp4_rl/skills/getup/policies/sku4q. The training is not bit-reproducible on a GPU: a run gives a get-up of its own, to
# be evaluated before use (mp4_rl/skills/getup/README.md).
set -eu
SEED=${1:-71}
PARENT=${2:-}
ITERS=${3:-1000}
if [ -z "$PARENT" ]; then
  run=$(ls -d runs/getup_sku4q_start/*_getup_start 2>/dev/null | tail -n 1)
  [ -n "$run" ] && PARENT=$(ls -v "$run"/model_*.pt | tail -n 1)
  [ -n "$PARENT" ] || { echo "no run in runs/getup_sku4q_start: give PARENT" >&2; exit 2; }
fi
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.getup.train \
  --resume "$PARENT" --limits --getup-phase 4 --getup-band 90 180 180 --getup-episode-s 8 \
  --init-std 0.03 --entropy-coef 0 --getup-success-gyro 0 --getup-end-on-success --getup-midfall 0.2 \
  --getup-mix 0.05 0.05 0.25 0.15 0.40 0.10 0.05 0.05 0.25 0.15 0.40 0.10 \
  --actor-hidden 512 256 128 --critic-hidden 512 256 128 --obs-norm --obs-norm-freeze 100 \
  --lr0 1e-5 --lr-max 5e-5 --critic-warmup 30 \
  --getup-action-rate=-0.1 --getup-action-rate-tilted 1.0 --getup-joint-vel=-5e-4 \
  --getup-filter 0.75 --getup-filter-start 0.75 --getup-filter-ramp 0 \
  --caps-temporal 2 --caps-spatial 40 --caps-obs-noise 0.05 \
  --getup-terrain --relief-pitch 0.02 --getup-terrain-stairs 4 --std-bounds 0.06 0.3 \
  --com-height-mm 61 70 \
  --robot sku4q --masses-json sku4q_masses_424g.json --display-collision \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-1536}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/getup_sku4q}" --tag getup_sku4q ${EXTRA:-}
