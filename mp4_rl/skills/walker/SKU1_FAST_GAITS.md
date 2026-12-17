# SKU1 fast gaits: status (experimental)

Work in progress on making the SKU1 run faster than the walker (about 0.29 m/s), and look more like an animal doing
it. Nothing here replaces the walker; each line has its own page with the details, the files and how to retrain it.
Help is welcome: the open problems are listed at the end.

| Gait | Page | Policy for the robot | Simulation | On the robot |
|---|---|---|---|---|
| Sprint (straight running) | [SPRINT.md](SPRINT.md) | `policies/sku1_sprint/sprint_sku1.mpxp` | 0.67 m/s at a 0.70 command, top 0.72 m/s; also stands, turns, and goes backward and sideways | Runs straight with the heading loop; published to the store with a 0.5 m/s cap |
| Gallop (gait schedule, Kenneth LKH) | [GALLOP.md](GALLOP.md) | `policies/sku1_gallop/gallop_sku1_*.mpxp` (five) | 3.5 Hz stride clock, reference stride from dog motion capture | 8 s runs at 0.45-0.5 m/s without falling (FdB, N2, Y1); details per policy in GALLOP.md |

All files are for the SKU1 only. Upload one with the SDK: `python -m mpx_tool rl upload <file>.mpxp --ip <robot>`.
`policies/sku1_gallop/robot_run.py` runs a loaded policy through a timed command profile and logs it.

## How each was made, in one line

- **Sprint:** the walker continued with a Grid Adaptive speed curriculum (after the MIT Mini Cheetah's "Rapid
  Locomotion" work) and a heading loop; `recipes/sprint.py`, `sprint.py`.
- **Gallop:** a reference stride fed forward under the policy's corrections on a stride clock, merged into one network
  for export; `schedule.py`, `style.py` and the gait-schedule options of `train.py`.

## Open problems (ideas welcome)

- **Sprint:** the fastest and most usable, but it is a fast trot, not an animal's run.
- **Gallop:** the board's tilt is about 10 deg median; some policies skew or wander off heading, and some keep stepping
  for a few seconds after a stop (GALLOP.md has each one).
- **Physics:** at a hip height of about 7 cm, a dog's gallop starts near 1.3 m/s (Froude number about 2.5). The
  robot's top speeds of 0.5-0.7 m/s are trot or bound territory, so the robot only gallops when it is trained to
  follow a gallop stride; reward for speed alone will not produce one.
- **Licence:** the gallop's stride is derived from dog motion capture, whose source and licence are not recorded here
  yet; public dog capture sets are often non-commercial (CC BY-NC), so check before any commercial use.
