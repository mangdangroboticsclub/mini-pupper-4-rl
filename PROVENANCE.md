# Provenance

What the shipped files are and where they came from.

| File | What it is | sha256 |
|---|---|---|
| `mp4_rl/skills/walker/policies/sku2/policy.npz` | The walker that ran on the robot: `mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt` exported (`mp4_rl.common.export`), the abductions' stand 12° wider, then copied with `--from-policy` for the published calibration file (the network unchanged) | `5f7f2d70864c377c87aef3ae7546ed9def5c7deac862e21b22644c6a083372dd` |
| `mp4_rl/skills/getup/policies/sku2/policy.npz` | The get-up that ran on the robot: `mp4_rl/skills/getup/checkpoints/sku2/getup/model_7543.pt` exported, then copied with `--from-policy` for the published calibration file (the network unchanged) | `6b537110f8924d66a648882b2ddc24b065a39450b718c9731f1ab57b91be5c6d` |
| `mp4_rl/skills/walker/checkpoints/sku2/walker_start/model_6297.pt` | The walker's starting checkpoint: it descends from an earlier stair-climbing walker, trained on an older model of the robot in [mini_pupper_4_sim](https://github.com/mangdangroboticsclub/mini_pupper_4_sim), then trained further on rough ground and stairs | `33cc59eb3bf1c7384dea50263c719b522cae5bece5997fcf87acbf879f42c4ca` |
| `mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt` | The walker's final checkpoint: `recipes/sku2/step1.sh` to `step4.sh` from the starting checkpoint (seeds 71, 81, 91, 101) | `290793f29f483421b0504a752cfdf4fb7b461ad37fbd0b48882f6ea9affd2712` |
| `mp4_rl/skills/getup/checkpoints/sku2/getup_start/model_6544.pt` | The get-up's starting checkpoint: a get-up trained with the earlier servo model fit (`md01`) and an earlier mass estimate of the robot, with a load on the hood and uneven ground | `690dd19d9e627e224d07bd581dae399c79b7e94afaf274d128bed8aa889f6c99` |
| `mp4_rl/skills/getup/checkpoints/sku2/getup/model_7543.pt` | The get-up's final checkpoint: `recipes/sku2/finetune.sh` from the starting checkpoint (seed 72) | `2ebb10d46af9561ee684a13362a5febf3afc734eba9cfa94abfc22e223f9ddc7` |
| `mp4_rl/skills/*/policies/sku2/sku2_contract.json`, `sku2_joint_limits.json` | Byte copies of the SKU2's calibration and joint limits from mini_pupper_4_sim 0.2.0 (`robot/assets/sku_2/measured/`), the files each policy was exported for | `86f1d330a9f30d7e…`, `9cad8e76f4b8bf50…` |
| `mp4_rl/skills/walker/policies/sku1/policy.npz` | The SKU1 walker that ran on the robot: `mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt` exported for the SKU1 (`mp4_rl.common.export --robot sku1`), the abductions' stand 12° wider | `0168c007d4c7a6d56495d64725cecdbade39dd18c31929f65952094a6727a492` |
| `mp4_rl/skills/getup/policies/sku1/policy.npz` | The SKU1 get-up that ran on the robot: `mp4_rl/skills/getup/checkpoints/sku1/getup/model_7543.pt` exported for the SKU1 | `563f3c6b6a400d205d9aa7ad1e3327e58c43566617c9b28ec6c5042216d7d95f` |
| `mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt` | The SKU1 walker's final checkpoint: `recipes/sku1/finetune.sh` from the SKU2 walker's final checkpoint (`checkpoints/sku2/walker/model_10793.pt`), seed 210, 1000 iterations; the run used the walk-mode joint limits estimated before the SKU1's legs were traced (the SKU2's measured ranges at the SKU1's calibration), where the recipe uses the traced limits | `b715fa03d141b467e7a3157e4e294248d1d9f4631ca652eb3aa0f8c94a786fac` |
| `mp4_rl/skills/getup/checkpoints/sku1/getup/model_7543.pt` | The SKU1 get-up's final checkpoint: `recipes/sku1/finetune.sh` from the get-up's starting checkpoint (`checkpoints/sku2/getup_start/model_6544.pt`), seed 71, 1000 iterations | `3bf8bef6b18d534f4c50c2017f91ccd56e493c1a6d66d93852f0fa4d30d1079b` |
| `mp4_rl/skills/walker/checkpoints/sku1/sprint/model_15790.pt` | The SKU1 sprint's final checkpoint (experimental): `recipes/sprint.py sku1` from the SKU1 walker's final checkpoint (`checkpoints/sku1/walker/model_11792.pt`, its action scale widened by `mp4_rl/common/rescale.py`), seed 310, 4096 robots, 3000 iterations, then 1000 more from that run's last checkpoint and grid with `--sprint-heading-share 0.5 --sprint-heading-weight 2` (`mp4_rl/skills/walker/SPRINT.md`) | `0bd163deead372902fcc5a65af044a8e15731733403fbcf42a8d4037a09949cc` |
| `mp4_rl/skills/walker/checkpoints/sku1/sprint/sprint_grid.json` | The sprint's command grid at the end of that run (`--grid` continues from it) | `f4b5372b0b9c6a27ab8efc17b610694f6355b4c325e14adf47bcac44705fff98` |
| `mp4_rl/skills/walker/policies/sku1_sprint/policy.npz` | The SKU1 sprint policy: `checkpoints/sku1/sprint/model_15790.pt` exported (`mp4_rl.common.export`); its `sku1_contract.json` and `sku1_joint_limits.json` are the byte copies below | `aae6c2f9070bdd8de7671bb205d6c5cdc3fb1e3284c2f760f50f3e24d9dff628` |
| `mp4_rl/skills/walker/policies/sku1_sprint/sprint_sku1.mpxp` | The same network packed for the Mini Pupper v4 firmware (its `tools/policy/export_mpxp.py --robot sku1 --controls stick --cmd-max 0.7 0.12 0.4`) | `0d1a7576b652ca64b8f3fdff581413332f02dc5b55c4bc306d853e5597ae6ff6` |
| `mp4_rl/skills/*/policies/sku1/sku1_contract.json`, `sku1_joint_limits.json` | Byte copies of the SKU1's calibration and joint limits from mini_pupper_4_sim 0.2.0 (`robot/assets/sku_1/measured/`), the files each SKU1 policy was exported for | `48720bbdd8828779…`, `8b1274d545b5cb9f…` |
| `mp4_rl/skills/walker/policies/sku4q/policy.npz` | Mini Pupper 4Q walker: exported from the last checkpoint of `recipes/sku4q/from_sku2.sh` (the SKU2's fine-tuned walker (`checkpoints/sku2/walker/model_10793.pt`), anchored to the SKU2's walker exported for the 4Q; 1000 iterations on the 4Q's plant with the SKU1's fine-tune settings, RTX 4090, Windows, `tools/train_sku4q_from_sku2.py`). Re-exported (`--from-policy`, the network unchanged) for mini_pupper_4_sim's corrected 4Q `pupper.xml` (its ghost body's meshes; the simulated robot is the same). The checkpoint (SHA-256 `11fa52d29dd9e5c664a61ef3e09d6efa78c9844d38535e74600b15b53826a824`) is not in the repository yet | `c5abad521860164d5ebf7bc5c9cd7ca99685a6441d97500fc3df1ae622a41e91` |
| `mp4_rl/skills/getup/policies/sku4q/policy.npz` | Mini Pupper 4Q get-up: exported from the last checkpoint of `recipes/sku4q/from_sku2.sh` (the get-up's starting checkpoint (`checkpoints/sku2/getup_start/model_6544.pt`); 1000 iterations on the 4Q's plant with the SKU1's fine-tune settings, RTX 4090, Windows, `tools/train_sku4q_from_sku2.py`). Re-exported as the walker. The checkpoint (SHA-256 `4a30a40345c74c5d4cc9dbe5f719e20861aa243caa04ee25f457d0c3b8d6431a`) is not in the repository yet | `01ac556669e58affd32e87a5f6de712f3f4aaa0bd0545f84c95fe812c1a4159a` |
| `mp4_rl/skills/*/policies/sku4q/sku4q_contract.json`, `sku4q_joint_limits.json` | Byte copies of the 4Q's calibration and joint limits from mini_pupper_4_sim 0.3.0 (`robot/assets/sku_4q/measured/`): the SKU1's traced limits on the same legs, at the 4Q's calibration | `068ef7fa8e9c7525…`, `afff1a4ca4c4da63…` |

The two starting checkpoints are given as they are: they are where the recipes begin, and their own training can't be
reproduced from this repository. The SKU1 recipes (`mp4_rl/skills/*/recipes/sku1/`) start from the SKU2 checkpoints above. The Mini Pupper 4Q's shipped policies come
from its `from_sku2.sh` recipes, which start from the same SKU2 checkpoints; its other recipes
(`mp4_rl/skills/*/recipes/sku4q/start_flat.sh` to `step5.sh`, `start.sh`, `finetune.sh`) start from nothing, a new
actor and critic, and have not produced a shipped policy. A
recipe run again gives a policy of its own (training on a GPU is not bit-reproducible, and the result depends on the
seed); the shipped checkpoints are the runs whose policies ran on the robots.

Each checkpoint's `config.json` holds only the run options that `--resume` and `mp4_rl.common.export` read. Each policy's
meta records its checkpoint's sha256 (`checkpoint_sha256`), the calibration's (`contract_sha256`), the joint limits'
(`bounds.info.limits_sha256`), the robot model's (`legs.model_sha256`), and `source_policy_sha256`, which
`mp4_rl.common.export --from-policy` records: the hash of the policy file the weights were copied from. Each policy's
`config.json` holds its training run's options and names the robot model, masses, joint limits and servo parameters
it was trained on by their names in mini_pupper_4_sim (`mp4_sim:...`) and their sha256; the SKU1 walker's names the
traced joint limits it is exported for (above).

## Data

| File | What it is |
|---|---|
| `mp4_rl/skills/getup/data/sku2_proven_reach.json` | How far each hip has moved towards the body's middle on the robot, per abduction bin (the 99.5th percentile, from at least 20 samples): summarised from 28 runs on the SKU2 (809.5 s); the logs are not part of this repository. `mp4_rl.skills.getup.eval.reach` compares a simulated get-up with it |
| `tests/cpu/data/feedback_glitches.npz` | Two excerpts of a SKU2 run log: a limp leg moved by hand with ten frames of impossible position readings, and a still stretch |
| `tests/cpu/data/sku2_imu_captures.npz` | Accelerometer captures from the SKU2 while trotting |
| `tests/cpu/data/firmware_trot_ticks.npz` | The firmware's trot (its gait and inverse kinematics, built on the host) tabulated at several speeds for one calibration |
| `tests/cpu/data/sku2_contract_test.json` | A calibration file with other offsets than the shipped one |
| `tests/data/compare_run/` | Small run and stream logs in the robot's log formats, for the tests of `tools/compare_run.py` |
| `tests/data/phase_restart_cross.json` | Scripted get-up cases played through the runner on a simulated board: the reference the GPU sequence test compares with |

The robot model, its measured data, the fitted servo parameters and the servo model code come from mini_pupper_4_sim;
the servo model builds on [BAM](https://github.com/Rhoban/bam). The masses were weighed and the joint limits measured by
hand on the robots the policies ran on.
