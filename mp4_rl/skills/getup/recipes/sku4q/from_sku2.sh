#!/bin/sh
# The Mini Pupper 4Q's get-up the way the SKU1's was made: resume the get-up's starting checkpoint (the SKU2's and the
# SKU1's: getup_start) on the 4Q's simulated plant, with the settings of the SKU1's get-up fine-tune
# (../sku1/finetune.sh). A second route to a 4Q get-up beside the one trained from scratch (start.sh, finetune.sh): one
# run, on a recipe that has made a shipped get-up.
#
#   sh mp4_rl/skills/getup/recipes/sku4q/from_sku2.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 71, PARENT to mp4_rl/skills/getup/checkpoints/sku2/getup_start/model_6544.pt, ITERS to 1000. Run
# from the repository root; output in runs/getup_sku4q_from_sku2. Environment: PYTHON (default .venv/bin/python), ENVS
# (robots, default 1536), OUT (the output folder), EXTRA (more flags, appended last; argparse keeps the last value
# given).
#
# The settings are finetune.sh's (the SKU1's fine-tune on the 4Q's plant: its model, calibration, joint limits and
# weighed masses, its head as a collision box, nothing on top); only the parent differs.
#
# Export the last checkpoint for the robot: .venv/bin/python -m mp4_rl.common.export <run>/model_<k>.pt <folder>.
# The training is not bit-reproducible on a GPU: a run gives a get-up of its own, to be evaluated before use.
set -eu
SEED=${1:-71}
PARENT=${2:-mp4_rl/skills/getup/checkpoints/sku2/getup_start/model_6544.pt}
ITERS=${3:-1000}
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
  --envs "${ENVS:-1536}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/getup_sku4q_from_sku2}" --tag getup_from_sku2 ${EXTRA:-}
