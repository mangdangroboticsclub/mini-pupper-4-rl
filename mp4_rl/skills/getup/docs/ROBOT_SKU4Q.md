# The walker and the get-up on the Mini Pupper 4Q

The Mini Pupper 4Q (`sku4q`) is the SKU1's legs and MD-300 servo modules on an Arduino UNO Q with its expansion board
and battery, 424 g as modelled; the UNO Media Carrier and its camera are optional and are not in the model the policies
are trained on. Both policies run on the UNO Q at 50 Hz with the Mini Pupper 4Q firmware (`mini_pupper_4q`):
the networks are evaluated on its Linux side from `.mpxp` files (`python/policies/`), and the runner (the observation,
the decoder, the fall detection and the hand-over) runs on its MCU. The **walker** (`mp4_rl/skills/walker/policies/sku4q`)
stands, walks in every direction, turns in place and rides out shoves; when the firmware detects a fall it hands over
to the **get-up** (`mp4_rl/skills/getup/policies/sku4q`), which puts the robot back on its feet, and then back to the
walker.

**The shipped policies** (both policy folders, and the firmware's `sku4q_recovery.mpxp` and `getup_sku4q.mpxp` made
from them) were trained by the second route below: the SKU2's checkpoints continued on the 4Q's plant with the SKU1's
fine-tune settings (`tools/train_sku4q_from_sku2.py`, 1000 iterations each, `PROVENANCE.md`). In simulation, on a
small sample, the walker tracks its commands as the SKU1's does on the SKU1's plant (0.95-1.04 of the commanded
speed, no falls, a 0.34-0.41 s trot) and the get-up stands up from every start pose in 1.3-1.7 s. They have not yet
been run on the robot.

## The robot in simulation

From [mini_pupper_4_sim](https://github.com/mangdangroboticsclub/mini_pupper_4_sim) 0.3.0, `robot/assets/sku_4q/`
(its README and `cad/sku_4q/` give how each file was made from the robot's STEP assembly):

- **Model:** the SKU1's leg and module meshes fitted onto the 4Q's assembly (0.57 mm RMS); the hip axes 100.1 mm apart
  (the SKU1's 97.1 mm); the UNO Q, the expansion board, the battery and the head as the body; the head as a collision box
  for the get-up (`--display-collision`). A URDF of the same robot is beside the MJCF (`urdf/`).
- **Masses** (`sku4q_masses_424g.json`): 424 g in all, the front pair of feet carrying 53 % and the rear 47 % (the
  weighed 203 g / 180 g), left and right 50 % each (220 g / 220 g); the centre of mass 4.3 mm in front of the body's
  middle, on its midline, and 65.9 mm above the floor. Its height was not weighed: the SKU1's measured one stands in
  (provisional, below).
- **Calibration** (`sku4q_contract.json`): this unit's offsets, FL +9 +10 +6, FR -5 +13 +20, RL -4 +15 -11, RR -4 -6 +2
  (abduction, hip, knee, as the web app's Settings > Calibration shows them).
- **Joint limits** (`sku4q_joint_limits.json`): the SKU1's, traced on the same legs, with the potentiometer track ends
  moved for the 4Q's calibration.

## Requirements

- The Mini Pupper 4Q firmware on the UNO Q, built and uploaded as its README describes. Its `sketch/board_config.h`
  carries the offsets above (`MPX_FACTORY_OFFSETS`) and writes them once over the stored ones (`MPX_CAL_SEED`).
- The robot's offsets must be those of the policies' `sku4q_contract.json`. Another unit: [Another unit](#another-unit).
- A hand ready on the stop, a foam mat for floor falls, and a stand to put the robot on between runs.

## Training the 4Q on a GPU

On the training PC (an NVIDIA GPU; one RTX 4090 runs every recipe at its default robot count), Linux or Windows
([On Windows](#on-windows) has the same steps in PowerShell). Until mini_pupper_4_sim's `v0.3.0` tag is published,
install it from a local checkout:

```sh
git clone https://github.com/mangdangroboticsclub/mini_pupper_4_rl.git && cd mini_pupper_4_rl
MP4_SIM_SOURCE=/path/to/mini_pupper_4_sim bash scripts/install/install.sh --mode gpu
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/cpu/test_sku4q.py      # the 4Q's recipes and files
```

One command runs everything in order, each stage from the last checkpoint of the one before, with every stage's
output in `runs/logs/` and both policies exported and checked at the end (`--trial` first runs the same chain at toy
size; a finished stage is skipped when the command is run again, so a stopped run continues from the stage it was in):

```sh
.venv/bin/python tools/train_sku4q.py --trial
.venv/bin/python tools/train_sku4q.py
```

The from-scratch walker is not there yet: its first full-size start (`start_flat.sh`, seed 11) stayed up but
shuffled (the numbers are in the [walker's page](../../walker/README.md#mini-pupper-4q)), and the stages after it
hold to that gait. Until that start is reworked, train the 4Q's walker by the second route. The from-scratch get-up
does not depend on the walker (`tools/train_sku4q.py --only getup`) and has not been run at full size.

The second route, not from scratch, is the way the SKU1's policies were made: the SKU2's checkpoints continued on the
4Q's plant with the SKU1's fine-tune settings (`recipes/sku4q/from_sku2.sh` of each skill), one run of 1000 iterations
per policy. `tools/train_sku4q_from_sku2.py` runs both and exports and checks them under `runs/from_sku2/`, apart from
the first route's runs, so the two can be compared in the evaluation and on the robot:

```sh
.venv/bin/python tools/train_sku4q_from_sku2.py
```

Or the first route's runs one by one, each from the newest run of the one before (the walker's and the get-up's chains are
independent and can run one after the other or on two GPUs):

```sh
# the walker: from scratch, then the SKU2's steps, then the SKU1's rough-ground fine-tune
sh mp4_rl/skills/walker/recipes/sku4q/start_flat.sh
sh mp4_rl/skills/walker/recipes/sku4q/start_rough.sh
sh mp4_rl/skills/walker/recipes/sku4q/step1.sh
sh mp4_rl/skills/walker/recipes/sku4q/step2.sh
sh mp4_rl/skills/walker/recipes/sku4q/step3.sh
sh mp4_rl/skills/walker/recipes/sku4q/step4.sh
sh mp4_rl/skills/walker/recipes/sku4q/step5.sh

# the get-up: from scratch, then the SKU1's fine-tune
sh mp4_rl/skills/getup/recipes/sku4q/start.sh
sh mp4_rl/skills/getup/recipes/sku4q/finetune.sh
```

The recipe tables are in the [walker's](../../walker/README.md#mini-pupper-4q) and the [get-up's](../README.md#the-recipes)
pages. Look at each stage before the next: its TensorBoard logs (`.venv/bin/tensorboard --logdir runs`), and from the
walker's `start_rough` and the get-up's `start` on, an evaluation of its export. A stage that has not learned what it
is for (the walker walking its commands on flat ground after `start_flat`; the get-up getting up from most poses after
`start`) is run again with another seed (the first argument) or more iterations (the last) before going on.

### On Windows

The same runs from PowerShell, in the repository's folder with `mini_pupper_4_sim` beside it
([uv](https://docs.astral.sh/uv/) and the NVIDIA driver 580 or newer installed). `tools/run_recipe.py` runs a recipe
from its `.sh` file without a shell ([INSTALL.md](../../../../docs/INSTALL.md#windows)):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install\install.ps1 -Mode gpu -SimSource ..\mini_pupper_4_sim
$py = ".venv\Scripts\python.exe"
& $py -m pytest tests\cpu\test_run_recipe.py tests\cpu\test_sku4q.py -q        # the 4Q's files and command lines

# everything with one command: a trial of the whole chain at toy size first, then the real runs
& $py tools\train_sku4q.py --trial
& $py tools\train_sku4q.py

# or stage by stage: the walker
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\start_flat.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\start_rough.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\step1.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\step2.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\step3.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\step4.sh
& $py tools\run_recipe.py mp4_rl\skills\walker\recipes\sku4q\step5.sh

# the get-up
& $py tools\run_recipe.py mp4_rl\skills\getup\recipes\sku4q\start.sh
& $py tools\run_recipe.py mp4_rl\skills\getup\recipes\sku4q\finetune.sh

& $py -m tensorboard.main --logdir runs                                          # the training curves
```

Each run resumes the last checkpoint of the newest run of the stage before it, so they are run in this order, one at
a time. A stage that stops (a closed window, a crash) is started again with the same command: it starts that stage
over, from the stage before it. The export and the checks of [From a run to the robot](#from-a-run-to-the-robot) are the same commands with
`& $py -m ...`; its evaluation scripts are shell scripts (WSL or Git Bash), and one evaluation is one command:

```powershell
& $py -m mp4_rl.skills.walker.eval.omni --policy mp4_rl\skills\walker\policies\sku4q --actuator md300 `
    --supply-v 10.5 12.6 --masses-json sku4q_masses_424g.json --seed 21 --per 24 --json runs\eval_walker_sku4q_omni.json
& $py -m mp4_rl.skills.getup.eval.getup_eval --policy mp4_rl\skills\getup\policies\sku4q --actuator md300 `
    --supply-v 10.5 12.6 --masses-json sku4q_masses_424g.json --seed 21 --robots 512 --seconds 8 `
    --starts left,right,back,nose,midfall,random --json runs\eval_getup_sku4q_gflat.json
```

The Windows path follows mini_pupper_4_sim's Windows support; the shipped SKU2 and SKU1 policies were trained on Linux.

## From a run to the robot

`tools/train_sku4q.py` leaves both exports, checked, in `runs/exports/sku4q_walker` and `sku4q_getup`: copy them over
the two `policies/sku4q` folders. By hand: export the last checkpoint of the walker's step 5 and of the get-up's
fine-tune for the 4Q, check them (`--check`: the network against its fixtures, the 4Q's calibration, joint limits and
model, the decoder's bounds; `mp4_rl.deploy.runner check` is the SKU2's runner and refuses every other robot's policy),
and evaluate them in simulation:

```sh
.venv/bin/python -m mp4_rl.common.export runs/walker_sku4q_step5/<run>/model_<k>.pt mp4_rl/skills/walker/policies/sku4q
.venv/bin/python -m mp4_rl.common.export runs/getup_sku4q/<run>/model_<k>.pt mp4_rl/skills/getup/policies/sku4q
.venv/bin/python tools/train_sku4q.py --check mp4_rl/skills/walker/policies/sku4q
.venv/bin/python tools/train_sku4q.py --check mp4_rl/skills/getup/policies/sku4q
sh mp4_rl/skills/walker/eval/sku4q.sh runs/eval_walker_sku4q omni_s21 push_s21 wrough_s21 wstairs_s21 classic_s21
sh mp4_rl/skills/getup/eval/sku4q.sh runs/eval_getup_sku4q gflat_s21 seq_s21
.venv/bin/python mp4_rl/skills/walker/eval/score.py runs/eval_walker_sku4q
.venv/bin/python mp4_rl/skills/getup/eval/score.py runs/eval_getup_sku4q
```

Then, in the firmware's checkout, make the two `.mpxp` files from the policy folders, the MCU's stripped copies, and
upload (`RL` is this repository):

```sh
python tools/policy_to_mpxp.py RL/mp4_rl/skills/walker/policies/sku4q python/policies/sku4q_recovery.mpxp \
    --template python/policies/sku1v2_recovery.mpxp --name sku4q_recovery_walker
python tools/policy_to_mpxp.py RL/mp4_rl/skills/getup/policies/sku4q python/policies/getup_sku4q.mpxp \
    --template python/policies/getup_sku1.mpxp --name sku4q_recovery_getup
python tools/build_policy_files.py
```

`policy_to_mpxp.py` takes the network, the calibration, the bounds and the decoder from the policy folder and the
firmware's own rules (timing, guards, the fall and hand-back) from the template; `--selftest RL` rebuilds the SKU1 files
from the SKU1 policies and checks every byte. Upload the sketch and restart the app (the firmware's Install / update),
then pick the walker on the RL page.

**The first runs of new policies:** lifted first (the robot on a block, every leg free), then standing and walking on
the floor, then placed falls on the mat, then shoves. Compare the robot's speed and turn with the simulated figures of
`eval/score.py` (`omni_s21`); the SKU1 on the same legs reached 0.64-0.85 of them ([ROBOT_SKU1.md](ROBOT_SKU1.md)).

## Safety

- **Abduction gears:** the servo module's abduction gear train is the robot's weak part. Feel the abductions by hand for
  new play or roughness after back flips and after each set of shoves, and stop if one feels rough.
- **Between runs, lift the robot onto its stand and let the servos cool.**
- **Hands off, and the robot still, at the start of every run:** the gyro's bias is measured then.
- **Never command joints near the potentiometer track ends.** The policies' bounds keep every target inside them; keep
  your own motions inside the same margins.
- **The media carrier and camera:** the policies are trained without them. With them on, the robot is heavier and its
  centre of mass higher; run the lifted and floor checks again, and keep the get-up's back flips on the mat.

## Weighing the robot again

The masses file is made from scale readings by `python -m mp4_sim.robot.weighing` (mini_pupper_4_sim, `docs/ROBOTS.md`,
"Adapting to another unit"): the total, the front and rear pairs of feet (which put the centre of mass along the body),
the left and right pairs (across), and the readings with one end raised (the height). The shipped file uses the total
of 424 g, the front/rear split of 203 g / 180 g and the left/right split of 220 g / 220 g; the raised readings would
replace the SKU1's height that stands in for the 4Q's:

```sh
.venv/bin/python -m mp4_sim.robot.weighing --robot sku4q --total 424 --front 203 --rear 180 --left 220 --right 220 \
    --raised-front RF --raised-rear RR --raised-mm H --note "unit 1" --out sku4q_masses_424g.json
```

(`--help` says which reading is which). After a new masses file, re-run the 4Q's recipes (the masses are part of the
plant they train on).

## Another unit

Another 4Q needs a calibration file of its own: `tools/make_contract.py` writes one from the robot's offsets and stand,
starting from the shipped one; then re-export both policies for it (the networks don't change) and make the `.mpxp`
files from those folders as above:

```sh
.venv/bin/python tools/make_contract.py offsets.json --note "unit 2" --out my_robot/sku4q_contract.json \
    --base mp4_rl/skills/walker/policies/sku4q/sku4q_contract.json
.venv/bin/python -m mp4_rl.common.export --from-policy mp4_rl/skills/walker/policies/sku4q my_robot/walker \
    --robot sku4q --contract my_robot/sku4q_contract.json
.venv/bin/python -m mp4_rl.common.export --from-policy mp4_rl/skills/getup/policies/sku4q my_robot/getup \
    --robot sku4q --contract my_robot/sku4q_contract.json
```

Where the stand moved far along a joint's track, the new bounds can cut motions the policy learned: the
evaluation on the new calibration shows what is left.
