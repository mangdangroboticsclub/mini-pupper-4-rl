#!/bin/sh
# Train the Mini Pupper 4Q's walker from scratch, stage 1 of 2 of its start: a new actor and critic on the 4Q's
# simulated plant, on flat ground, inside the walker's starting command ranges.
#
#   sh mp4_rl/skills/walker/recipes/sku4q/start_flat.sh [SEED] [ITERS]
#
# SEED defaults to 11, ITERS to 3000. Run from the repository root; output in runs/walker_sku4q_start_flat.
# Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 4096), OUT (the output folder), EXTRA (more
# flags, appended last; argparse keeps the last value given).
#
# The 4Q's walker is trained in seven runs: start_flat.sh and start_rough.sh make its starting checkpoint (what
# walker_start/ is for the SKU2), step1.sh to step4.sh widen the commands, add the kicks and the printed-stair flights
# held to that start's gait (as the SKU2's steps 1-4), and step5.sh rides rough ground over the whole command range (as
# the SKU1's fine-tune). mp4_rl/skills/walker/README.md, "Mini Pupper 4Q", has the table.
#
# The settings:
# - from scratch (--fresh): ELU 128-128-64 actor and critic, the walker's action scale (0.25 rad abduction, 0.5 hip and
#   knee) and 10-frame observation history, action std 0.5 at the start, learning rate 1e-3 (adaptive), no critic
#   warm-up and no anchor;
# - commands: the walker's starting ranges (0.12 m/s forward, sideways and backward, 1.0 rad/s turning in place,
#   0.6 rad/s while walking), the default command mix, the PI heading loop at 0.4 rad/s;
# - terrain: flat; rewards the walker's (apex foot clearance, stumble, progress, overspeed); a tilt over 1.0 rad ends an
#   episode;
# - plant: the 4Q (--robot sku4q: its model, calibration, weighed masses sku4q_masses_424g.json and the joint limits in
#   walk mode), the abductions' stand 12 deg wider, the get-up's self-collision (legs against legs, the hip cans and the
#   body: the short body puts the legs close together), the whole robot's centre of mass drawn 61-70 mm above the floor
#   (the 4Q's model with its weighed masses: 65.9 mm), the MD-300 servo model with a 3S supply (10.5-12.6 V) and
#   winding resistance x0.95-1.15;
# - kicks of 0-0.3 m/s every 4-8 s;
# - model_1000/2000/3000.pt are kept besides every 50th.
#
# The training is not bit-reproducible on a GPU: a run gives a walker of its own, to be evaluated
# (mp4_rl/skills/walker/eval/sku4q.sh) before the next stage.
set -eu
SEED=${1:-11}
ITERS=${2:-3000}
# shellcheck disable=SC2086
exec env -u PYTHONPATH PYTHONPATH="$PWD" WANDB_MODE=disabled MUJOCO_GL=egl "${PYTHON:-.venv/bin/python}" -B \
  -m mp4_rl.skills.walker.train \
  --fresh --init-std 0.5 --lr0 1e-3 --critic-warmup 0 --entropy-coef 0.005 \
  --terrain flat --max-init-level 0 \
  --foot-softness 0.005 0.02 --friction 0.4 1.3 --tilt-limit 1.0 \
  --clearance apex --clearance-weight -2 --stumble -0.5 --progress 2 --overspeed -2 --omni-promote-rel 0.8 \
  --heading-law pi --heading-wz 0.4 --vx-max 0.12 --omni-mix default --cmd-ramp 0 \
  --push-mps 0 0.3 --push-interval 4 8 --push-fall-grace 2 --save-at 1000 2000 3000 \
  --robot sku4q --masses-json sku4q_masses_424g.json --limits --stand-offset-abd 12 \
  --leg-leg-contacts --com-height-mm 61 70 \
  --actuator md300 --supply-v 10.5 12.6 --r-scale 0.95 1.15 \
  --envs "${ENVS:-4096}" --iters "$ITERS" --seed "$SEED" --out "${OUT:-runs/walker_sku4q_start_flat}" \
  --tag start_flat ${EXTRA:-}
