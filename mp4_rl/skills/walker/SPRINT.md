# The sprint (experimental)

Fast running for the walker, trained the way the MIT Mini Cheetah was taught to run at 3.9 m/s in
"Rapid Locomotion via Reinforcement Learning" (Margolis, Yang, Paigwar, Chen, Agrawal; RSS 2022,
[arXiv:2205.02824](https://arxiv.org/abs/2205.02824), code at
[Improbable-AI/rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl)).

**Status:** a SKU1 sprint policy is trained and shipped (`policies/sku1_sprint/`, "The shipped SKU1 sprint" below): in
simulation it runs 0.67 m/s at a 0.70 m/s command and tops out at 0.72 m/s, where the walker reaches 0.29 m/s, and
holds its line within 0.03 to 0.11 m over 8 s under the robot's heading loop. No SKU2 sprint has been trained. The
recipes' settings are starting points taken from the paper and scaled to this robot, not tuned results.

## Why the walker is slow today

Measured in simulation on the SKU1's plant (flat ground, 3 robots per command, CPU, seed 21):

| Forward command | Shipped walker (`policies/sku1`) | The same network, action scale widened |
|---|---|---|
| 0.10 m/s | 0.100 m/s | 0.100 m/s |
| 0.20 m/s | 0.19 m/s | 0.20 m/s |
| 0.50 m/s | 0.22 m/s | 0.29 m/s |
| 0.80 m/s | 0.06 m/s (nearly stalls) | not measured |

Three things hold it back:

1. **It was never asked to go faster.** Its commands end at 0.20 m/s; a neural network does not extrapolate a gait.
2. **Its action scale bounds the stride.** An action in [-1, 1] moves a hip or knee servo at most 0.5 rad from the
   stand. On the SKU1's leg that is a stride of at most 60 mm at the stand's height (89 mm at 0.75 rad, 116 mm at
   1.0 rad, which is still inside the 60° walking band). The second column above is the shipped network with nothing
   changed but that clip: it already walks a third faster at a 0.50 m/s command.
3. **Its training fights speed.** Stairs, rough ground and hard kicks teach caution; the paper measured that training
   on rough ground costs top speed on flat ground.

## What is taken from the paper

| The paper | Here |
|---|---|
| Grid Adaptive curriculum: a grid of (forward speed, yaw rate) cells; a well-tracked command opens its neighbours, so fast straight runs and fast turns are learned before their infeasible combinations are ever asked | `sprint.py` (`GridCurriculum`), drawn by the walker's command term for a share of the commands. Cells 0.1 m/s by 0.5 rad/s from -0.3 to 1.5 m/s and ±3 rad/s; open at the start from -0.2 to 0.3 m/s and ±1 rad/s (what the walker does) |
| Success: mean tracking rewards above 0.8 (speed) and 0.5 (yaw) of their maximum, from the released code; a success adds 0.2 to the weights of the cell and its neighbours | The same thresholds on two kernels of their own (0.15 m/s and 0.5 rad/s wide), scored after a 1 s settle for at least 3 s, and not on a fall. Checked on the shipped walker: it passes on what it was trained for and fails in the 0.2-0.3 m/s cell |
| Flat ground only | `--terrain flat --tile 30`: one 30 m tile (a 1.6 m tile is left within two seconds at 1 m/s) |
| Friction 0.05-4.0, restitution, payload, centre of mass, motor strength ±10 % | Friction 0.3-2.0 (a smooth floor to carpet), foot softness, base mass ±10 %, centre of mass, supply 10.5-12.6 V and winding resistance (the plant's own draws) |
| No kicks | One tier of light kicks (to 0.4 m/s), so the result still rides out a shove |
| A penalty on body height and orientation ("the robot tends to sink its body at high speeds") | `base_sink`: only on the body more than 10 mm below its stand; the body may rise. The walker's uprightness term is kept |
| From scratch | From the shipped walker with its action scale widened to 1.0 rad (`common/rescale.py`: the same policy), held near it only inside the walker's own command range; the exploration noise raised to at least 0.10 at the start |
| Teacher-student: a latent of the hidden plant parameters, estimated from 15 steps of history | **Not done.** The actor already reads 10 frames of history (which lets it adapt to the plant without an explicit latent) and the critic sees privileged state. A latent encoder would change the policy file and the firmware's runner; it is the next step if the robot falls well short of the simulation at speed |

## How fast can it get

The SKU1 run reached 0.72 m/s in simulation (its command grid opened to 0.9 m/s). The bounds:

- The hip servo's fit gives a no-load speed of about 16 rad/s at 12 V (supply over back-EMF constant, 12 / 0.73). With
  a 10 cm leg that puts a foot at roughly 1.0 to 1.3 m/s relative to the body, which bounds the running speed in
  simulation. The grid ends at 1.5 m/s for that reason.
- On the robots the walker reached 0.64 to 0.91 of its simulated speed (the walker's page). The same ratio on a sprint
  would give about 0.7 to 1.0 m/s on the floor.
- The paper's own measure, the Froude number v² / (g · leg length), is 5.1 for the Mini Cheetah. This robot's servos
  run out long before that (1.0 m/s on a 7 cm stand is about 1.5).

## Running it

On Linux (or WSL, or Git Bash) from the repository root, with the `gpu` install:

```sh
sh mp4_rl/skills/walker/recipes/sku1/sprint.sh           # the SKU1; recipes/sku2/sprint.sh for the SKU2
```

It first writes the parent in the wide action scale (`runs/sprint_sku1/start/`), then trains 3000 iterations on 2048
robots into `runs/sprint_sku1/<run>/`. `ENVS=4096` is the paper's size if the GPU has the memory. The script's header
lists every setting; `[SEED] [PARENT] [ITERS]`, `ENVS`, `OUT`, `ANCHOR`, `GRID` and `EXTRA` work as in the other
recipes.

On Windows without `sh` (PowerShell, from the repository root), `recipes/sprint.py` runs the same two steps with the
same settings (a test checks that it builds the shell recipes' command lines):

```powershell
.venv\Scripts\python.exe mp4_rl\skills\walker\recipes\sprint.py sku1                  # or sku2
.venv\Scripts\python.exe mp4_rl\skills\walker\recipes\sprint.py sku1 --envs 4096
.venv\Scripts\python.exe mp4_rl\skills\walker\recipes\sprint.py sku1 --envs 64 --iters 5 --out runs\sprint_quick   # a quick check
```

`--seed`, `--parent`, `--iters`, `--envs`, `--out`, `--anchor` and `--grid` stand for the recipes' arguments; flags after
`--` go to the trainer. This repository's installer is a shell script; on Windows the same install by hand, with
[uv](https://docs.astral.sh/uv/) and an NVIDIA driver 580 or newer (mini_pupper_4_sim supports Windows with an NVIDIA
GPU):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -c requirements\constraints.txt --torch-backend=cu130 -r requirements\gpu.txt "mp4-sim @ git+https://github.com/mangdangroboticsclub/mini_pupper_4_sim.git@v0.2.0" -e .
.venv\Scripts\python.exe -m mp4_sim.envs.patch_warp
```

The sprint was run on Linux only (on a CPU); on Windows it has not been run. WSL 2 with the shell installer and
recipes is the route this repository's own instructions cover.

**A quick check without a GPU** (8 robots, 2 iterations, a few minutes; it proves the pipeline, not the policy):

```sh
ENVS=8 OUT=runs/sprint_quick EXTRA="--device cpu" sh mp4_rl/skills/walker/recipes/sku1/sprint.sh "" "" 2
```

**What to watch** (TensorBoard, `Curriculum/sprint/`):

| Key | Meaning |
|---|---|
| `vx_max` | the fastest forward command that can be drawn: it starts at 0.3 and should climb. This is the curve that says whether the sprint is being learned |
| `wz_max`, `vx_min` | the same for turning and for running backward |
| `area` | the open cells' share of the grid (the paper's "command area") |
| `success`, `fell` | of the commands judged in the last rollout, the share that passed and that ended in a fall |

`sprint_grid.json` beside the checkpoints holds the whole grid (weights, trials and successes per cell). To continue a
run, give its last checkpoint and its grid:

```sh
GRID=runs/sprint_sku1/<run>/sprint_grid.json sh mp4_rl/skills/walker/recipes/sku1/sprint.sh 311 runs/sprint_sku1/<run>/model_<k>.pt 2000
```

**If `vx_max` stops climbing early** (for a few hundred iterations), in this order: more exploration
(`EXTRA="--std-floor 0.15"`); wider kernels for the judgement (`--sprint-std 0.2 0.5`); drop the anchor
(`--beta0 0`), which costs the walker's own gait; a softer clearance term (`--clearance-weight -1`). If it climbs but
`fell` stays high, lower the share of sprint commands (`--sprint-share 0.4`) or narrow the friction range.

## Evaluating a run

```sh
.venv/bin/python -m mp4_rl.common.export runs/sprint_sku1/<run>/model_<k>.pt runs/exports/sprint_sku1
.venv/bin/python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --json runs/eval_sprint/ladder.json
.venv/bin/python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --friction 1.5 2.0    # carpet-like grip
.venv/bin/python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --friction 0.3 0.4    # a slippery floor
WALKER=runs/exports/sprint_sku1 sh mp4_rl/skills/walker/eval/sku1.sh runs/eval_sprint omni_s21 push_s21      # still a walker?
```

To watch it, `--video` writes a clip of one robot running 0.3, 0.5 and 0.7 m/s in turn (the command, the speed and the
distance run are drawn on the frames):

```sh
.venv/bin/python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --video runs/eval_sprint/run.mp4
```

`eval/sprint.py` runs a ladder of forward commands (0.2 to 1.4 m/s) on a 40 m flat tile and prints, per command, the
speed reached, its ratio to the command, the spread between robots, the largest tilt and the falls; `top_speed` is the
fastest speed on a command without a fall. For comparison, the shipped SKU1 walker with its action scale widened and no
training gives 0.29 m/s at a 0.50 m/s command.

## Running straighter

On the robot a forward command runs with the firmware's heading loop closed (the same PI loop as `common/heading.py`:
it turns the heading error into a small yaw-rate command, at most 0.4 rad/s). So what keeps a sprint on its line is how
well the policy follows those small corrections at speed. The grid's commands draw their yaw rate anywhere inside a
cell, so a policy trained on them alone rarely ran exactly straight at speed. The first SKU1 sprint
(`model_14791`, 8 robots per speed, 8 s runs, flat ground, seed 21):

| Speed | Off its line, open loop | Off its line, with the heading loop | Heading at the end, with the loop |
|---|---|---|---|
| 0.30 m/s | 0.16 m | 0.03 m | 0.6° |
| 0.50 m/s | 1.97 m | 0.29 m | 2.8° |
| 0.70 m/s | 1.04 m | 0.57 m (0.13 m per metre run) | 6.2° |

The fix trains what the robot does: a share of the sprint commands is held by the PI loop (`--sprint-heading-share`),
and those pay for the heading kept (`--sprint-heading-weight`, exp(-(error / 0.1 rad)²)). The grid does not judge them,
so the speed curriculum goes on as before. To continue a finished run (on Windows, from the repository root):

```powershell
.venv\Scripts\python.exe mp4_rl\skills\walker\recipes\sprint.py sku1 --parent runs\sprint_sku1\<run>\model_<k>.pt `
    --grid runs\sprint_sku1\<run>\sprint_grid.json --iters 1000 --envs 4096 --out runs\sprint_straight_sku1 `
    -- --sprint-heading-share 0.5 --sprint-heading-weight 2
```

(`sh mp4_rl/skills/walker/recipes/sku1/sprint.sh` takes the same as `GRID=... EXTRA="--sprint-heading-share 0.5
--sprint-heading-weight 2"` and `[SEED] [PARENT] [ITERS]`.) Then compare the two with the heading loop, the way the
robot runs them; the `off line` column is the one to watch, and the speed should stay where it was:

```powershell
.venv\Scripts\python.exe -m mp4_rl.common.export runs\sprint_straight_sku1\<run>\model_<k>.pt runs\exports\sprint_straight_sku1
.venv\Scripts\python.exe -m mp4_rl.skills.walker.eval.sprint --policy runs\exports\sprint_straight_sku1 --speeds 0.3 0.5 0.7 --per 16 --seconds 8 --heading-loop
```

These settings are a starting point, not a tuned result: if the speed drops, lower the share (0.3); if it still drifts,
raise the weight (4).

The run above gave the shipped policy (next section). The same ladder after it (`model_15790`, same robots and seed):

| Speed | Speed reached | Off its line, with the heading loop | Heading at the end, with the loop |
|---|---|---|---|
| 0.30 m/s | 0.31 m/s | 0.11 m | 0.4° |
| 0.50 m/s | 0.53 m/s | 0.04 m | 0.3° |
| 0.70 m/s | 0.67 m/s | 0.03 m | 0.8° |
| 0.90 m/s | 0.72 m/s | 0.07 m | 1.4° |

No falls. At 0.50 and 0.70 m/s the drift fell from 0.29 and 0.57 m to 0.04 and 0.03 m; at 0.30 m/s it is larger than
before (0.11 m against 0.03 m). The top speed is unchanged (0.72 m/s at a 0.90 m/s command: the servos' limit).

## The shipped SKU1 sprint

`policies/sku1_sprint/` is the policy of the two runs above, on a GPU (4096 robots, seed 310):

1. `recipes/sprint.py sku1`: 3000 iterations from the SKU1 walker's checkpoint
   (`checkpoints/sku1/walker/model_11792.pt`, its action scale widened by `common/rescale.py`), to `model_14791`;
2. `recipes/sprint.py sku1 --parent .../model_14791.pt --grid .../sprint_grid.json --iters 1000 --
   --sprint-heading-share 0.5 --sprint-heading-weight 2`: the straight run, to `model_15790`.

| File | What it is |
|---|---|
| `policies/sku1_sprint/policy.npz` (and its `config.json`, calibration and joint limits) | `checkpoints/sku1/sprint/model_15790.pt` exported (`mp4_rl.common.export`): a walking policy, 450 inputs, 12 targets, 1.0 rad action scale on hip and knee |
| `policies/sku1_sprint/sprint_sku1.mpxp` | The same network packed for the Mini Pupper v4 firmware with its `tools/policy/export_mpxp.py` (`--robot sku1 --controls stick --cmd-max 0.7 0.12 0.4`: the app's stick commands up to 0.7 m/s forward, 0.12 m/s sideways, 0.4 rad/s) |
| `checkpoints/sku1/sprint/model_15790.pt`, `config.json` | The final checkpoint and the options `--resume` and the export read |
| `checkpoints/sku1/sprint/sprint_grid.json` | The command grid at the end of the run (forward commands open up to 0.9 m/s): `--grid` continues from it |

To check it, export it again, or train on from it:

```sh
.venv/bin/python -m mp4_rl.skills.walker.eval.sprint --policy mp4_rl/skills/walker/policies/sku1_sprint --speeds 0.3 0.5 0.7 0.9 --per 8 --seconds 8 --heading-loop
.venv/bin/python -m mp4_rl.common.export mp4_rl/skills/walker/checkpoints/sku1/sprint/model_15790.pt runs/exports/sprint_sku1
.venv/bin/python mp4_rl/skills/walker/recipes/sprint.py sku1 --parent mp4_rl/skills/walker/checkpoints/sku1/sprint/model_15790.pt --grid mp4_rl/skills/walker/checkpoints/sku1/sprint/sprint_grid.json --iters 1000
```

On a robot with the v4 firmware, the `.mpxp` uploads with the SDK (`mpx rl upload sprint_sku1.mpxp`) and runs from the
app's RL skills. The numbers above are simulation; no robot measurements are recorded here, and the points of "On the
robot" below apply.

## On the robot

An exported sprint policy is a walking policy (`kind` "walk", 450 inputs, 12 targets, 50 Hz) whose `policy.npz` carries
its own action scale (1.0 rad on hip and knee instead of 0.5), inside the same 60° band and the same joint limits.
`python -m mp4_rl.deploy.runner check --policy DIR` checks it like any other. Before running one:

- evaluate it first (above), including the omni and kick evaluations: a sprint run can lose some of the walker's
  steadiness;
- raise the speed command in steps (0.2, 0.4, 0.6 m/s ...) with room in front and something soft around;
- watch the servos' temperature: running near the servos' top speed draws more current than walking.

Firmware that plays fixed gaits (no policy runner on board) cannot run it; the Mini Pupper v4 firmware loads policy
folders (the get-up's robot guides, `../getup/docs/`).

## What is where

```
sprint.py                 GridCurriculum and SprintOptions (torch only)
task.py                   the command term draws and judges sprint commands; base_sink; Curriculum/sprint/* log
train.py                  --sprint-* flags, --tile, --device, --std-floor; writes sprint_grid.json
../../common/rescale.py   a checkpoint in another action scale, the same policy
recipes/sku1/sprint.sh, recipes/sku2/sprint.sh
recipes/sprint.py         the same recipes without a shell (Windows)
eval/sprint.py            the speed ladder
policies/sku1_sprint/     the shipped SKU1 sprint policy and its firmware file
checkpoints/sku1/sprint/  its final checkpoint, options and command grid
../../../tests/cpu/test_sprint.py, ../../../tests/gpu/test_sprint_env.py
```
