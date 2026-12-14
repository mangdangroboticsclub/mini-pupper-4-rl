#!/usr/bin/env python
"""Train the Mini Pupper 4Q's walker and get-up the way the SKU1's were made, in one go: the SKU2's checkpoints
continued on the 4Q's plant with the SKU1's fine-tune settings (``recipes/sku4q/from_sku2.sh`` of each skill), then
both policies exported and checked. One run of 1000 iterations each: a second, shorter route to 4Q policies beside
the training from scratch (``tools/train_sku4q.py``), on recipes that have made shipped policies.

    python tools/train_sku4q_from_sku2.py               # the walker, then the get-up
    python tools/train_sku4q_from_sku2.py --trial       # the same at toy size first (64 robots, 5 iterations)
    python tools/train_sku4q_from_sku2.py --only walker

Run it from the repository root with the environment's Python (Windows: ``.venv\\Scripts\\python.exe``). Everything
is under its own root, ``runs/from_sku2``, so it can run beside ``tools/train_sku4q.py`` (GPU memory allowing): the
runs in ``<root>/walker_sku4q_from_sku2`` and ``<root>/getup_sku4q_from_sku2``, each stage's output in ``<root>/logs``,
the exported policies in ``<root>/exports/sku4q_walker`` and ``sku4q_getup``. The walker's anchor (the SKU2's walker
exported for the 4Q) is made first, in ``<root>/walker_sku4q_from_sku2/anchor_sku4q``. A finished stage is skipped
when the command is run again (``--redo`` runs it again).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location("train_sku4q", Path(__file__).with_name("train_sku4q.py"))
t4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t4)

# skill, recipe, its output folder under the root, the checkpoint it resumes (the recipe's default)
STAGES = (
    ("walker", "from_sku2", "walker_sku4q_from_sku2", "mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt"),
    ("getup", "from_sku2", "getup_sku4q_from_sku2", "mp4_rl/skills/getup/checkpoints/sku2/getup_start/model_6544.pt"),
)
ANCHOR_FROM = "mp4_rl/skills/walker/policies/sku2"      # the walker's anchor: this policy exported for the 4Q
TRIAL = {"root": "runs/trial_from_sku2", "envs": "64", "iters": "5"}


def anchor(a, python: str) -> str:
    """The SKU2's walker exported for the 4Q, made once."""
    out = Path(a.root) / "walker_sku4q_from_sku2" / "anchor_sku4q"
    if not (out / "policy.npz").is_file():
        cmd = [python, "-B", "-m", "mp4_rl.common.export", "--from-policy", ANCHOR_FROM, t4.posix(out), "--robot", "sku4q"]
        env = t4.child_env({"PYTHONPATH": os.getcwd(), "WANDB_MODE": "disabled"})
        if t4.run(cmd, env, Path(a.root) / "logs" / "walker_anchor.log") != 0:
            raise SystemExit(f"[4q] the walker's anchor could not be exported (see {t4.posix(Path(a.root) / 'logs')})")
    return t4.posix(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(s[0] for s in STAGES), help="one policy (default: both)")
    ap.add_argument("--trial", action="store_true",
                    help=f"toy size: {TRIAL['envs']} robots, {TRIAL['iters']} iterations, in {TRIAL['root']}")
    ap.add_argument("--root", help="the output root (default runs/from_sku2; --trial: " + TRIAL["root"] + ")")
    ap.add_argument("--envs", help="robots in every stage (default: ENVS, else each recipe's own)")
    ap.add_argument("--max-envs", type=int, help="at most this many robots in a stage (if the GPU runs out of memory)")
    ap.add_argument("--iters", help="iterations of every stage (default: each recipe's own)")
    ap.add_argument("--redo", action="store_true", help="run finished stages again")
    ap.add_argument("--no-export", action="store_true", help="train only")
    a = ap.parse_args(argv)
    if a.trial:
        a.root, a.envs, a.iters = a.root or TRIAL["root"], a.envs or TRIAL["envs"], a.iters or TRIAL["iters"]
    a.root = a.root or "runs/from_sku2"
    if not (Path("mp4_rl") / "skills").is_dir():
        raise SystemExit("run it from the repository root (the folder with mp4_rl/ and tools/)")
    python = os.environ.get("PYTHON") or sys.executable
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    t0 = time.time()
    exported = {}
    for skill, name, folder, parent in STAGES:
        if a.only and skill != a.only:
            continue
        held = anchor(a, python) if skill == "walker" else None
        last = t4.stage(skill, name, folder, parent, held, a, python)
        if not a.no_export:
            exported[skill] = t4.export(skill, last, a, python)
    print(f"[4q] all done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    for skill, out in exported.items():
        print(f"[4q]   {skill}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
