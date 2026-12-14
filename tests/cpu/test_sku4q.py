"""The Mini Pupper 4Q (``--robot sku4q``) through the skills: its policy folders (the robot's files, the decoder's
clamps, the forward pass), export for the 4Q, the trainers' options on its plant (masses, CoM height, display box, leg
contacts, no load on top), every recipe's command line and how each finds its parent, and the evaluation scripts."""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from mp4_sim import paths as sim_paths
from mp4_sim import robots

from mp4_rl import skills
from mp4_rl.common import bounds as L
from mp4_rl.common.policy import Bounds
from mp4_rl.common.policy_file import NumpyPolicy, fixture_tolerance

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
WALKER = "mp4_rl/skills/walker/recipes/sku4q"
GETUP = "mp4_rl/skills/getup/recipes/sku4q"
PLANT = {"robot": "sku4q", "masses_json": "sku4q_masses_424g.json", "com_height_mm": (61.0, 70.0)}
LOCAL = ("/home", "/tmp", "wandb", "runs/")


def _meta(d: Path) -> dict:
    return json.loads(str(np.load(d / "policy.npz")["meta"]))


def _export(*args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    import mp4_sim
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(Path(mp4_sim.__file__).resolve().parents[1])])
    r = subprocess.run([PY, "-B", "-m", "mp4_rl.common.export", *map(str, args)], capture_output=True, text=True,
                       cwd=REPO, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _recipe(cwd: Path, rel: str, *args, **env):
    """Run a recipe with a stand-in interpreter that records its arguments: (the result, the trainer's argv)."""
    if os.name == "nt" or shutil.which("sh") is None:
        pytest.skip("runs the recipe with sh (tests/cpu/test_run_recipe.py covers tools/run_recipe.py)")
    dump = cwd / "argv"
    stub = cwd / "py"
    stub.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done >> {dump}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    r = subprocess.run(["sh", str(REPO / rel), *args], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, "PYTHON": str(stub), **env})
    argv = dump.read_text().splitlines() if dump.exists() else []
    return r, argv


def _run(root: Path, folder: str, tag: str, *iters: int) -> Path:
    """A fake training run under ``root/runs/<folder>``: its checkpoints and the config.json beside them."""
    d = root / "runs" / folder / f"20270101_000000_s1_{tag}"
    d.mkdir(parents=True)
    for k in iters:
        (d / f"model_{k}.pt").write_bytes(b"")
    (d / "config.json").write_text("{}")
    return d


def _walker(argv):
    from mp4_rl.skills.walker import train as tw
    a = tw.build_parser().parse_args(argv[argv.index("mp4_rl.skills.walker.train") + 1:])
    src = tw.fresh_options(a) if a.fresh else {"action_scale": [0.25, 0.5, 0.5] * 4, "history": 10}
    return a, tw.walker_options(a, src, 0)


def _plant(o):
    assert (o.robot, o.masses_json, o.com_height_mm) == (PLANT["robot"], PLANT["masses_json"], PLANT["com_height_mm"])
    assert o.attachment is None                     # trained bare: no lidar, no load on top
    assert (o.actuator, o.supply_v_range, o.r_scale_range) == ("md300", (10.5, 12.6), (0.95, 1.15))


# ------------------------------------------------------------------------------------------------ the robot
def test_the_4q_is_a_robot_of_the_bank_and_of_mp4_sim():
    assert "sku4q" in skills.ROBOTS and robots.get("sku4q") is robots.SKU4Q
    robots.check_files("sku4q")
    for name in skills.REGISTRY:
        assert skills.policy_folder(name, "sku4q").is_dir()
        assert (skills.folder(name) / "eval" / "sku4q.sh").is_file()


def test_its_limits_are_traced_and_match_its_calibration():
    """Both trainers run with --limits: the 4Q's limits file is not provisional and was made at its calibration."""
    for kind in ("walk", "getup"):
        L.refuse_provisional(kind, robot="sku4q")
    assert L.limits_contract_check(robot="sku4q")["match"]


# ------------------------------------------------------------------------------------------------ the policy folders
@pytest.mark.parametrize("name", sorted(skills.REGISTRY))
def test_the_policy_folders_are_the_4qs(name):
    d = skills.policy_folder(name, "sku4q")
    assert sorted(p.name for p in d.iterdir()) == ["config.json", "policy.npz", "sku4q_contract.json",
                                                   "sku4q_joint_limits.json"]
    r = robots.SKU4Q
    for f in (r.contract_json, r.limits_json):
        assert (d / f.name).read_bytes() == f.read_bytes()
    meta = NumpyPolicy(d / "policy.npz").meta
    assert meta["robot"] == meta["legs"]["robot"] == "sku4q"
    assert meta["legs"]["model"] == "robot/assets/sku_4q/pupper.xml"
    assert meta["legs"]["model_sha256"] == sim_paths.sha256(r.xml)
    assert meta["contract_sha256"] == sim_paths.sha256(r.contract_json)
    assert meta["bounds"]["info"]["limits_sha256"] == sim_paths.sha256(r.limits_json)
    assert meta["stand_offset_abd_deg"] == (12.0 if name == "walker" else 0.0)
    if name == "getup":
        assert meta["limits"] and meta["bounds"]["info"]["hip_envelope"] == "sku4q_hip_envelope.json"
    Bounds.from_meta(meta["bounds"])
    for text in (json.dumps(meta), (d / "config.json").read_text()):
        assert not any(s in text for s in LOCAL), text[:200]
    p = NumpyPolicy(d / "policy.npz")
    z = np.load(d / "policy.npz", allow_pickle=False)
    assert np.abs(p(z["fixture_obs"]) - z["fixture_act"]).max() < fixture_tolerance(z["fixture_act"])


def test_a_checkpoint_exports_for_the_4q(tmp_path):
    """The exporter's path for a 4Q run: a get-up checkpoint with --robot sku4q --limits."""
    out = tmp_path / "getup_sku4q"
    _export(REPO / "mp4_rl/skills/getup/checkpoints/sku2/getup_start/model_6544.pt", out, "--robot", "sku4q", "--limits")
    m = _meta(out)
    assert m["robot"] == "sku4q" and m["kind"] == "getup" and m["limits"]
    assert m["bounds"]["info"]["limits_sha256"] == sim_paths.sha256(robots.SKU4Q.limits_json)
    assert (out / "sku4q_contract.json").read_bytes() == robots.SKU4Q.contract_json.read_bytes()


# ------------------------------------------------------------------------------------------------ the walker recipes
def test_the_walker_starts_from_scratch_on_flat_ground(tmp_path):
    pytest.importorskip("mjlab")
    r, argv = _recipe(tmp_path, f"{WALKER}/start_flat.sh")
    assert r.returncode == 0, r.stderr
    a, o = _walker(argv)
    assert a.fresh and a.resume is None and a.anchor is None
    assert (a.seed, a.iters, a.envs, a.out, a.tag) == (11, 3000, 4096, "runs/walker_sku4q_start_flat", "start_flat")
    assert a.limits and a.leg_leg_contacts and o.stand_offset_abd_deg == 12.0
    assert o.history == 10 and tuple(o.action_scale) == (0.25, 0.5, 0.5) * 4
    _plant(o)


def test_the_walker_start_on_rough_ground_resumes_the_newest_flat_run(tmp_path):
    pytest.importorskip("mjlab")
    r, argv = _recipe(tmp_path, f"{WALKER}/start_rough.sh")
    assert r.returncode == 2 and "runs/walker_sku4q_start_flat" in r.stderr and argv == []
    run = _run(tmp_path, "walker_sku4q_start_flat", "start_flat", 50, 2999, 300)
    r, argv = _recipe(tmp_path, f"{WALKER}/start_rough.sh")
    assert r.returncode == 0, r.stderr
    a, o = _walker(argv)
    assert a.resume == f"{run.relative_to(tmp_path)}/model_2999.pt" and not a.fresh
    assert (a.seed, a.out, a.tag) == (21, "runs/walker_sku4q_start_rough", "start_rough")
    assert o.terrain == "rough"
    _plant(o)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_the_walker_steps_chain_and_hold_to_the_4qs_own_walker(tmp_path, n):
    pytest.importorskip("mjlab")
    rough = _run(tmp_path, "walker_sku4q_start_rough", "start_rough", 3000, 6000)
    start = f"{rough.relative_to(tmp_path)}/model_6000.pt"
    if n > 1:                           # nothing to resume yet: the step names the run it needs
        r, _ = _recipe(tmp_path, f"{WALKER}/step{n}.sh")
        assert r.returncode == 2 and f"runs/walker_sku4q_step{n - 1}" in r.stderr
        prev = _run(tmp_path, f"walker_sku4q_step{n - 1}", f"step{n - 1}", 6100, 7000)
    r, argv = _recipe(tmp_path, f"{WALKER}/step{n}.sh")
    assert r.returncode == 0, r.stderr
    a, o = _walker(argv)
    parent = start if n == 1 else f"{prev.relative_to(tmp_path)}/model_7000.pt"
    assert a.resume == parent
    # steps 1-4 are held to the 4Q's starting walker, step 5 to step 4's walker over the whole range
    assert a.anchor == (parent if n == 5 else start)
    assert a.anchor_range == ([0.2, 0.2, 2.0, 1.0] if n == 5 else [0.12, 0.12, 1.0, 0.6])
    assert a.beta0 == (10.0 if n == 5 else 5.0)
    assert o.terrain == ("rough" if n == 5 else "narrow")
    assert (a.out, a.tag, a.seed) == (f"runs/walker_sku4q_step{n}", f"step{n}", {1: 71, 2: 81, 3: 91, 4: 101, 5: 211}[n])
    assert a.limits and a.leg_leg_contacts and o.stand_offset_abd_deg == 12.0
    _plant(o)


def test_the_walker_steps_take_the_sku2s_settings(tmp_path):
    """Steps 1-4 are the SKU2's steps on the 4Q's plant: the same flags except the plant's and the paths."""
    pytest.importorskip("mjlab")
    plant = {"--robot", "--masses-json", "--leg-leg-contacts", "--com-height-mm", "--attachment-lidar", "--out", "--tag",
             "--anchor", "--resume"}

    def flags(argv):
        tr = argv[argv.index("mp4_rl.skills.walker.train") + 1:]
        out, key = {}, None
        for t in tr:
            if t.startswith("--"):
                key = t.split("=")[0]
                out[key] = [t.split("=", 1)[1]] if "=" in t else []
            elif key:
                out[key].append(t)
        return {k: v for k, v in out.items() if k not in plant}

    _run(tmp_path, "walker_sku4q_start_rough", "start_rough", 1)
    for n in (1, 2, 3, 4):
        if n > 1:
            _run(tmp_path, f"walker_sku4q_step{n - 1}", f"step{n - 1}", 1)
        d4, d2 = tmp_path / f"q{n}", tmp_path / f"s{n}"
        d2.mkdir()
        d4.mkdir()
        _, q = _recipe(tmp_path, f"{WALKER}/step{n}.sh")
        (tmp_path / "argv").unlink()
        seed = {1: "71", 2: "81", 3: "91", 4: "101"}[n]             # the SKU2's seeds: the 4Q's are the same
        _, s = _recipe(d2, f"mp4_rl/skills/walker/recipes/sku2/step{n}.sh", seed, "x/model_1.pt")
        assert flags(q) == flags(s), n


# ------------------------------------------------------------------------------------------------ the get-up recipes
def test_the_get_up_starts_from_scratch(tmp_path):
    pytest.importorskip("mjlab")
    from mp4_rl.skills.getup import train as tg
    r, argv = _recipe(tmp_path, f"{GETUP}/start.sh")
    assert r.returncode == 0, r.stderr
    a = tg.parse_args(argv[argv.index("mp4_rl.skills.getup.train") + 1:])
    assert a.resume is None and (a.seed, a.iters, a.envs) == (31, 6000, 2048)
    assert (a.out, a.tag) == ("runs/getup_sku4q_start", "getup_start")
    assert a.limits and a.display_collision and a.obs_norm and a.init_std == 0.1
    assert a.actor_hidden == a.critic_hidden == [512, 256, 128]
    o = tg.task_options(a)
    _plant(o)
    assert o.display_collision and o.filter_alpha == 0.75 and tuple(o.band_deg[:3]) == (90.0, 180.0, 180.0)


def test_the_get_up_fine_tune_resumes_the_newest_start(tmp_path):
    pytest.importorskip("mjlab")
    from mp4_rl.skills.getup import train as tg
    r, _ = _recipe(tmp_path, f"{GETUP}/finetune.sh")
    assert r.returncode == 2 and "runs/getup_sku4q_start" in r.stderr
    run = _run(tmp_path, "getup_sku4q_start", "getup_start", 1000, 5999)
    r, argv = _recipe(tmp_path, f"{GETUP}/finetune.sh")
    assert r.returncode == 0, r.stderr
    a = tg.parse_args(argv[argv.index("mp4_rl.skills.getup.train") + 1:])
    assert a.resume == f"{run.relative_to(tmp_path)}/model_5999.pt"
    assert (a.seed, a.iters, a.out, a.tag) == (71, 1000, "runs/getup_sku4q", "getup_sku4q")
    assert a.getup_terrain and a.caps_temporal == 2.0 and a.caps_spatial == 40.0
    o = tg.task_options(a)
    _plant(o)
    assert o.display_collision


def test_the_get_up_fine_tune_is_the_sku1s_without_the_lidar(tmp_path):
    pytest.importorskip("mjlab")
    _run(tmp_path, "getup_sku4q_start", "getup_start", 1)
    _, q = _recipe(tmp_path, f"{GETUP}/finetune.sh")
    d = tmp_path / "sku1"
    d.mkdir()
    _, s = _recipe(d, "mp4_rl/skills/getup/recipes/sku1/finetune.sh")
    drop = ("--getup-attachment", "--resume", "--robot", "--masses-json", "--out", "--tag")

    def flags(argv):
        tr = argv[argv.index("mp4_rl.skills.getup.train") + 1:]
        keep, skip = [], False
        for t in tr:
            if t.startswith("--"):
                skip = t.split("=")[0].startswith(drop)
            if not skip:
                keep.append(t)
        return keep

    assert flags(q) == flags(s)


# ------------------------------------------------------------------------------------------------ the evaluation
def test_the_walker_eval_runs_on_the_4qs_plant(tmp_path):
    pytest.importorskip("mjlab")
    from mp4_sim.robot.model import masses_path

    from mp4_rl.common.classic_gait import ClassicPolicy
    from mp4_rl.skills.walker.eval import omni
    out = tmp_path / "out"
    r, argv = _recipe(tmp_path, "mp4_rl/skills/walker/eval/sku4q.sh", str(out), "omni_s21", "classic_s21")
    assert r.returncode == 0, r.stderr
    text = "\n".join(argv)
    assert "mp4_rl/skills/walker/policies/sku4q" in text and "sku1" not in text and "--attachment" not in text
    cl = argv[argv.index("--classic") - 2:]
    args = omni.make_parser().parse_args(cl[cl.index("mp4_rl.skills.walker.eval.omni") + 1:])
    assert args.classic and args.robot == "sku4q" and args.masses_json == "sku4q_masses_424g.json"
    plant = L.eval_plant(ClassicPolicy("cpu").meta, **L.eval_flags(args))
    assert plant["robot"] == "sku4q" and masses_path(args.masses_json, plant["robot"]).is_file()


def test_the_get_up_eval_runs_on_the_4qs_plant(tmp_path):
    out = tmp_path / "out"
    r, argv = _recipe(tmp_path, "mp4_rl/skills/getup/eval/sku4q.sh", str(out), "gflat_s21", "seq_s21")
    assert r.returncode == 0, r.stderr
    text = "\n".join(argv)
    assert "mp4_rl/skills/getup/policies/sku4q" in text and "mp4_rl/skills/walker/policies/sku4q" in text
    assert "sku4q_masses_424g.json" in text and "sku1" not in text and "--attachment" not in text
