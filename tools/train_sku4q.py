#!/usr/bin/env python
"""Train the Mini Pupper 4Q's walker and get-up in one go: every 4Q recipe in order, each from the stage before it,
then both policies exported and checked. Works without a POSIX shell (Windows).

    python tools/train_sku4q.py                 # everything: the walker's seven runs, then the get-up's two
    python tools/train_sku4q.py --trial         # the same chain at toy size first (64 robots, 5 iterations a stage)
    python tools/train_sku4q.py --only getup    # one policy's chain
    python tools/train_sku4q.py --check FOLDER  # check an exported 4Q policy folder, nothing else

Run it from the repository root with the environment's Python (Windows: ``.venv\\Scripts\\python.exe``). The stages
are the recipes in ``mp4_rl/skills/<skill>/recipes/sku4q/`` with their own settings (``tools/run_recipe.py`` reads each
``.sh``); this tool only hands each stage the last checkpoint of the stage before it (and steps 1-4 their anchor, the
walker's starting checkpoint), so nothing depends on which run folder is the newest.

- Output: ``runs/<stage folder>/<run>/`` as the recipes write it, each stage's console output also in
  ``runs/logs/<skill>_<stage>.log``, the exported policies in ``runs/exports/sku4q_walker`` and ``sku4q_getup``
  (``mp4_rl.common.export``, then ``--check``): those two folders are what goes to the robot. ``--check`` is the
  4Q's check of a policy folder: the network against its fixtures, the 4Q's calibration, joint limits and model, the
  decoder's bounds (``mp4_rl.deploy.runner check`` is the SKU2's runner and refuses every other robot's policy).
- Stopping and starting again: a finished stage leaves ``DONE.json`` in its run folder and is skipped the next time;
  a stage that was interrupted starts over (the stages before it are kept). ``--redo`` runs every stage again.
- ``ENVS`` (or ``--envs``) sets the robot count of every stage (default: each recipe's own), ``--max-envs`` only
  lowers the stages above it, ``EXTRA`` is passed to every trainer.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_recipe", Path(__file__).with_name("run_recipe.py"))
run_recipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_recipe)

# skill, recipe, its output folder under the root, the stage it resumes, the stage it is anchored to (None: the recipe's
# default, which for step 5 is its parent)
STAGES = (
    ("walker", "start_flat", "walker_sku4q_start_flat", None, None),
    ("walker", "start_rough", "walker_sku4q_start_rough", "start_flat", None),
    ("walker", "step1", "walker_sku4q_step1", "start_rough", "start_rough"),
    ("walker", "step2", "walker_sku4q_step2", "step1", "start_rough"),
    ("walker", "step3", "walker_sku4q_step3", "step2", "start_rough"),
    ("walker", "step4", "walker_sku4q_step4", "step3", "start_rough"),
    ("walker", "step5", "walker_sku4q_step5", "step4", None),
    ("getup", "start", "getup_sku4q_start", None, None),
    ("getup", "finetune", "getup_sku4q", "start", None),
)
LAST = {"walker": "step5", "getup": "finetune"}         # the stage each policy is exported from
TRIAL = {"root": "runs/trial_all", "envs": "64", "iters": "5"}


def posix(p) -> str:
    return str(p).replace(os.sep, "/")


def finished(out: Path):
    """The last checkpoint of the newest finished run in ``out`` (a run with DONE.json), or None."""
    for run in sorted((d for d in out.glob("*") if (d / "DONE.json").is_file()), reverse=True):
        found = run_recipe.checkpoints(str(run))
        if found:
            return posix(found[-1])
    return None


def run(cmd: list, env: dict, log: Path) -> int:
    """Run ``cmd``, its output to the console and appended to ``log``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
        except KeyboardInterrupt:
            p.terminate()
            raise
        return p.wait()


def child_env(changes: dict) -> dict:
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")     # lines as they are printed, in one encoding
    for name, value in changes.items():
        env.pop(name, None)
        if value is not None:
            env[name] = value
    return env


def stage(skill: str, name: str, folder: str, parent, anchor, a, python: str) -> str:
    """Run one stage unless it is finished; its last checkpoint."""
    out = Path(a.root) / folder
    label = f"{skill} {name}"
    done = None if a.redo else finished(out)
    if done:
        print(f"[4q] {label}: already done ({done})", flush=True)
        return done
    recipe = REPO / "mp4_rl" / "skills" / skill / "recipes" / "sku4q" / f"{name}.sh"
    args = ["-"] + ([parent] if "PARENT=" in recipe.read_text() else []) + [a.iters or "-"]
    env = {k: v for k, v in os.environ.items() if k not in ("OUT", "ANCHOR")}
    env["OUT"] = posix(out)
    if anchor:
        env["ANCHOR"] = anchor
    if a.envs:
        env["ENVS"] = str(a.envs)
    argv, changes = run_recipe.command(recipe, args, env)
    if a.max_envs and int(argv[argv.index("--envs") + 1]) > a.max_envs:        # a smaller card: cap this stage
        env["ENVS"] = str(a.max_envs)
        argv, changes = run_recipe.command(recipe, args, env)
    before = {d.name for d in out.glob("*")}
    print(f"[4q] {label}: started {time.strftime('%Y-%m-%d %H:%M:%S')}" + (f", from {parent}" if parent else ""),
          flush=True)
    t0 = time.time()
    code = run([python, *argv], child_env(changes), Path(a.root) / "logs" / f"{skill}_{name}.log")
    if code != 0:
        raise SystemExit(f"[4q] {label} failed (exit {code}); its output is in {posix(Path(a.root) / 'logs')}. Run the "
                         f"same command again to continue from this stage.")
    new = sorted(d for d in out.glob("*") if d.is_dir() and d.name not in before)
    found = run_recipe.checkpoints(str(new[-1])) if new else []
    if not found:
        raise SystemExit(f"[4q] {label} wrote no checkpoint in {posix(out)}")
    last = posix(found[-1])
    hours = (time.time() - t0) / 3600
    (new[-1] / "DONE.json").write_text(json.dumps({"checkpoint": last, "hours": round(hours, 3)}))
    print(f"[4q] {label}: done in {hours:.2f} h ({last})", flush=True)
    return last


def check(folder) -> int:
    """An exported policy folder as a Mini Pupper 4Q policy: 0 if every line is ok."""
    import numpy as np
    from mp4_sim import paths as sim_paths
    from mp4_sim import robots

    from mp4_rl.common.policy import Bounds
    from mp4_rl.common.policy_file import NumpyPolicy, fixture_tolerance
    d, r, bad = Path(folder), robots.get("sku4q"), 0

    def line(name: str, ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        print(f"{name}: {'ok' if ok else 'FAIL'} ({text})")

    policy = NumpyPolicy(d / "policy.npz")
    meta = policy.meta
    z = np.load(d / "policy.npz", allow_pickle=False)
    err, tol = float(np.abs(policy(z["fixture_obs"]) - z["fixture_act"]).max()), fixture_tolerance(z["fixture_act"])
    line("fixtures", err < tol, f"max |numpy - torch| {err:.2e}, limit {tol:.2e}")
    line("robot", meta.get("robot") == "sku4q" and (meta.get("legs") or {}).get("model_sha256") == sim_paths.sha256(r.xml),
         f"{meta.get('robot')}, model {str((meta.get('legs') or {}).get('model_sha256'))[:12]}")
    line("calibration", meta.get("contract_sha256") == sim_paths.sha256(r.contract_json)
         and (d / r.contract_json.name).read_bytes() == r.contract_json.read_bytes(), r.contract_json.name)
    line("joint limits", ((meta.get("bounds") or {}).get("info") or {}).get("limits_sha256") == sim_paths.sha256(r.limits_json)
         and (d / r.limits_json.name).read_bytes() == r.limits_json.read_bytes(), r.limits_json.name)
    try:
        Bounds.from_meta(meta["bounds"])
        line("bounds", True, f"{meta.get('kind')}, stand offset {meta.get('stand_offset_abd_deg', 0.0)} deg")
    except Exception as e:      # noqa: BLE001  (whatever the bounds refuse, the folder is not usable)
        line("bounds", False, str(e))
    return 1 if bad else 0


def export(skill: str, checkpoint: str, a, python: str) -> str:
    out = posix(Path(a.root) / "exports" / f"sku4q_{skill}")
    env = child_env({"PYTHONPATH": os.getcwd(), "WANDB_MODE": "disabled"})
    log = Path(a.root) / "logs" / f"{skill}_export.log"
    for what, cmd in (("the export", [python, "-B", "-m", "mp4_rl.common.export", checkpoint, out]),
                      ("the policy check", [python, "-B", posix(Path(__file__).resolve()), "--check", out])):
        if run(cmd, env, log) != 0:
            raise SystemExit(f"[4q] {skill}: {what} failed (see {posix(log)})")
    print(f"[4q] {skill}: exported and checked: {out}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(LAST), help="one policy's chain (default: both)")
    ap.add_argument("--trial", action="store_true",
                    help=f"toy size, to see every stage start and hand over: {TRIAL['envs']} robots, {TRIAL['iters']} "
                         f"iterations a stage, in {TRIAL['root']}")
    ap.add_argument("--root", help="the output root (default runs; --trial: " + TRIAL["root"] + ")")
    ap.add_argument("--envs", help="robots in every stage (default: ENVS, else each recipe's own)")
    ap.add_argument("--max-envs", type=int, help="at most this many robots in a stage (if the GPU runs out of memory)")
    ap.add_argument("--iters", help="iterations of every stage (default: each recipe's own)")
    ap.add_argument("--redo", action="store_true", help="run finished stages again")
    ap.add_argument("--no-export", action="store_true", help="train only")
    ap.add_argument("--check", metavar="FOLDER", help="check an exported 4Q policy folder and stop")
    a = ap.parse_args(argv)
    if a.check:
        return check(a.check)
    if a.trial:
        a.root, a.envs, a.iters = a.root or TRIAL["root"], a.envs or TRIAL["envs"], a.iters or TRIAL["iters"]
    a.root = a.root or "runs"
    if not (Path("mp4_rl") / "skills").is_dir():
        raise SystemExit("run it from the repository root (the folder with mp4_rl/ and tools/)")
    python = os.environ.get("PYTHON") or sys.executable
    try:
        sys.stdout.reconfigure(errors="replace")        # a console that cannot show a character must not stop a run
    except (AttributeError, ValueError):
        pass
    t0 = time.time()
    last, exported = {}, {}
    for skill, name, folder, parent, anchor in STAGES:
        if a.only and skill != a.only:
            continue
        last[skill, name] = stage(skill, name, folder, last.get((skill, parent)), last.get((skill, anchor)), a, python)
        if name == LAST[skill] and not a.no_export:
            exported[skill] = export(skill, last[skill, name], a, python)
    print(f"[4q] all done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    for skill, out in exported.items():
        print(f"[4q]   {skill}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
