#!/bin/sh
# Train the Mini Pupper 4Q's get-up from scratch: a new actor and critic on the 4Q's simulated plant, on flat ground,
# through the get-up task's reverse curriculum of start poses. Its last checkpoint is the 4Q's starting checkpoint
# (what getup_start/ is for the SKU2 and the SKU1); finetune.sh continues it.
#
#   sh mp4_rl/skills/getup/recipes/sku4q/start.sh [SEED] [ITERS]
#
# SEED defaults to 31, ITERS to 6000. Run from the repository root; output in runs/getup_sku4q_start. Environment: PYTHON
# (default .venv/bin/python), ENVS (robots, default 2048), OUT (the output folder), EXTRA (more flags, appended last;
# argparse keeps the last value given).
#
# The settings:
# - from scratch (no --resume): ELU 512-256-128 actor and critic with observation normalisation, action std 0.1 at the
#   start, PPO's entropy bonus 0.005, learning rate 1e-3 (adaptive, at most 1e-2), no critic warm-up;
# - the action band 90/180/180 deg (abduction, hip, knee) about the stand inside the 4Q's joint limits (the SKU1's,
#   traced on the same legs, at the 4Q's calibration), a 4 s phase clock, a target filter of 0.75 (the robot's);
# - starts: the task's reverse curriculum (crouched, partly rolled, on a side, nose down, then on the back and random
#   over the first 1000 iterations), 8 s episodes, an episode ends once the robot is up;
# - costs on the action rate and joint speed (as the fine-tunes), no smoothness loss yet (finetune.sh adds it);
# - plant: the 4Q (--robot sku4q: its model, calibration, joint limits and weighed masses sku4q_masses_424g.json), its
#   head as a collision box on the body (--display-collision), the whole robot's centre of mass drawn 61-70 mm above the
#   floor, the MD-300 servo model with a 3S supply (10.5-12.6 V) and winding resistance x0.95-1.15;
# - flat ground (finetune.sh adds rough ground and the printed stairs).
#
# The training is not bit-reproducible on a GPU: evaluate the result (mp4_rl/skills/getup/eval/sku4q.sh with
# GETUP=<the run exported>) before the fine-tune.
set -eu
SEED=${1:-31}
ITERS=${2:-6000}
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.getup.train \
  --limits --getup-phase 4 --getup-band 90 180 180 --getup-episode-s 8 \
  --init-std 0.1 --entropy-coef 0.005 --getup-success-gyro 0 --getup-end-on-success \
  --actor-hidden 512 256 128 --critic-hidden 512 256 128 --obs-norm \
  --lr0 1e-3 --lr-max 1e-2 --critic-warmup 0 \
  --getup-action-rate=-0.1 --getup-action-rate-tilted 1.0 --getup-joint-vel=-5e-4 \
  --getup-filter 0.75 --getup-filter-start 0.75 --getup-filter-ramp 0 \
  --com-height-mm 61 70 \
  --robot sku4q --masses-json sku4q_masses_424g.json --display-collision \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-2048}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/getup_sku4q_start}" --tag getup_start \
  ${EXTRA:-}
