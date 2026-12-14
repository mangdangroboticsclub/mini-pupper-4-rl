#!/bin/sh
# The Mini Pupper 4Q's walker the way the SKU1's was made: continue the SKU2's fine-tuned walker on the 4Q's simulated
# plant and on rough ground, held near the SKU2 walker over the whole command range (../sku1/finetune.sh on the 4Q's
# plant). A second route to a 4Q walker beside the one trained from scratch (start_flat.sh to step5.sh): one run, on a
# recipe that has made a shipped walker.
#
#   sh mp4_rl/skills/walker/recipes/sku4q/from_sku2.sh [SEED] [PARENT] [ITERS]
#
# SEED defaults to 210, PARENT to mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt (the SKU2's fine-tuned
# walker, a checkpoint with its run's config.json beside it), ITERS to 1000. Run from the repository root; output in
# runs/walker_sku4q_from_sku2. Environment: PYTHON (default .venv/bin/python), ENVS (robots, default 1024), OUT (the
# output folder), ANCHOR (a policy folder; default OUT/anchor_sku4q), EXTRA (more flags, appended last; argparse keeps
# the last value given).
#
# The anchor is the shipped SKU2 walker re-exported for the 4Q (its decoder clamps from the 4Q's calibration and joint
# limits; the same network). Make it before the first run (tools/train_sku4q_from_sku2.py does):
#
#   .venv/bin/python -m mp4_rl.common.export --from-policy mp4_rl/skills/walker/policies/sku2 runs/walker_sku4q_from_sku2/anchor_sku4q --robot sku4q
#
# The settings are the SKU1's fine-tune's (../sku1/finetune.sh) except the plant: the 4Q (--robot sku4q: its model,
# calibration, weighed masses sku4q_masses_424g.json and joint limits in walk mode) and no lidar. They are step5.sh's,
# with the SKU2's walker as the parent and the anchor instead of the 4Q's own.
#
# Export the last checkpoint for the robot: .venv/bin/python -m mp4_rl.common.export <run>/model_<k>.pt <folder>.
# The training is not bit-reproducible on a GPU: a run gives a walker of its own, to be evaluated before use.
set -eu
SEED=${1:-210}
PARENT=${2:-mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt}
ITERS=${3:-1000}
OUT=${OUT:-runs/walker_sku4q_from_sku2}
ANCHOR=${ANCHOR:-$OUT/anchor_sku4q}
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
  --envs "${ENVS:-1024}" --iters "$ITERS" --seed "$SEED" --out "$OUT" --tag from_sku2 ${EXTRA:-}
