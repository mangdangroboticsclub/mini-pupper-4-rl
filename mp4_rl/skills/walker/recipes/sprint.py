#!/usr/bin/env python
"""The sprint recipes (``sku1/sprint.sh``, ``sku2/sprint.sh``) without a shell, for Windows.

    python mp4_rl/skills/walker/recipes/sprint.py sku1
    python mp4_rl/skills/walker/recipes/sprint.py sku1 --envs 4096
    python mp4_rl/skills/walker/recipes/sprint.py sku1 --envs 64 --iters 5 --out runs/sprint_quick        # a quick check
    python mp4_rl/skills/walker/recipes/sprint.py sku1 --seed 311 --parent runs/sprint_sku1/<run>/model_<k>.pt \\
        --grid runs/sprint_sku1/<run>/sprint_grid.json --iters 2000                                       # continue a run

The same two steps with the same settings as the shell recipes (their headers describe them;
``tests/cpu/test_sprint.py`` checks that both give the same command lines): the parent in the wide action scale
(``mp4_rl.common.rescale``, unless ``--parent`` names one or it is already there), then the trainer
(``mp4_rl.skills.walker.train``). It runs them in this interpreter, from the repository root wherever it is started.
Anything after ``--`` goes to the trainer last (argparse keeps the last value given), as the recipes' ``EXTRA``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
WALKER = "mp4_rl/skills/walker"
ROBOTS = {
    "sku1": {"seed": 310, "ckpt": "model_11792.pt",
             "plant": ["--robot", "sku1", "--masses-json", "sku1_masses_413g.json", "--limits", "--stand-offset-abd",
                       "12", "--leg-leg-contacts", "--com-height-mm", "61", "70"]},
    "sku2": {"seed": 311, "ckpt": "model_10793.pt", "plant": ["--limits", "--stand-offset-abd", "12"]},
}
ACTION_SCALE = ["0.25", "1.0", "1.0"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot", choices=sorted(ROBOTS))
    ap.add_argument("--seed", type=int, help="default 310 (sku1), 311 (sku2)")
    ap.add_argument("--parent", help="a checkpoint in the wide action scale (default: OUT/start/, made if missing)")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--envs", type=int, default=2048, help="robots")
    ap.add_argument("--out", help="the output folder (default runs/sprint_<robot>)")
    ap.add_argument("--anchor", help="a policy folder (default the robot's shipped walker)")
    ap.add_argument("--grid", help="a sprint_grid.json of an earlier run to start the curriculum from")
    return ap


def commands(a, extra=()) -> tuple[list | None, list]:
    """The recipe's two command lines: ``mp4_rl.common.rescale``'s (None when ``--parent`` is given) and
    ``mp4_rl.skills.walker.train``'s."""
    r = ROBOTS[a.robot]
    out = a.out or f"runs/sprint_{a.robot}"
    rescale = None
    parent = a.parent
    if not parent:
        parent = f"{out}/start/{r['ckpt']}"
        rescale = [f"{WALKER}/checkpoints/{a.robot}/walker/{r['ckpt']}", f"{out}/start", "--action-scale", *ACTION_SCALE]
    train = [
        "--resume", parent, "--anchor", a.anchor or f"{WALKER}/policies/{a.robot}", "--anchor-mask", "inrange",
        "--anchor-range", "0.20", "0.20", "2.0", "1.0",
        "--beta0", "5", "--beta-hold", "100000", "--beta-decay", "0", "--critic-warmup", "30", "--lr0", "1e-4",
        "--entropy-coef", "0.01", "--std-floor", "0.10",
        "--terrain", "flat", "--tile", "30",
        "--foot-softness", "0.005", "0.02", "--friction", "0.3", "2.0", "--tilt-limit", "1.0",
        "--clearance", "apex", "--clearance-weight", "-2", "--stumble", "-0.5", "--progress", "2", "--overspeed", "-2",
        "--heading-law", "pi", "--heading-wz", "0.4", "--vx-max", "0.12",
        "--omni-mix", "spin_up", "--omni-shares", "0.20", "0.25", "0.40", "0.05", "0.10", "--cmd-full", "--cmd-ramp", "0",
        "--cmd-fast-share", "0.4", "--cmd-fast-wz", "1.0", "2.0", "--yaw-zero-share", "0.3", "--yaw-hold-weight", "2.0",
        "--yaw-hold-std", "0.10",
        "--spin-progress-weight", "1.0",
        "--sprint-share", "0.6", "--sprint-vx", "-0.3", "1.5", "--sprint-wz", "-3", "3", "--sprint-bin", "0.1", "0.5",
        "--sprint-init-vx", "-0.2", "0.3", "--sprint-init-wz", "-1", "1", "--sprint-thresholds", "0.8", "0.5",
        "--sprint-std", "0.15", "0.5",
        "--sprint-settle", "1", "--sprint-min", "3", "--sprint-step", "0.2", *(["--sprint-grid", a.grid] if a.grid else []),
        "--base-sink", "-500", "--base-sink-margin-mm", "10",
        "--push-mps", "0", "0.4", "--push-interval", "5", "10", "--push-fall-grace", "2", "--anchor-push-mask", "2",
        "--save-at", "500", "1000", "2000",
        *r["plant"],
        "--actuator", "md300", "--supply-v", "10.5", "12.6", "--r-scale", "0.95", "1.15",
        "--envs", str(a.envs), "--iters", str(a.iters), "--seed", str(a.seed if a.seed is not None else r["seed"]),
        "--out", out, "--tag", f"sprint_{a.robot}", *extra,
    ]
    return rescale, train


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    os.chdir(REPO)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.environ.setdefault("WANDB_MODE", "disabled")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    rescale, train = commands(a, extra)
    if rescale is not None and not (Path(rescale[1]) / Path(rescale[0]).name).is_file():
        from mp4_rl.common import rescale as rescale_tool
        rescale_tool.main(rescale)
    from mp4_rl.skills.walker import train as trainer
    trainer.main(train)


if __name__ == "__main__":
    main()
