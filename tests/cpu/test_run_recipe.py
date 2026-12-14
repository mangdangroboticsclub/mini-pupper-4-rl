"""``tools/run_recipe.py`` (recipes without a POSIX shell): for every recipe it reads, the same trainer command line and
environment as ``sh`` gives, with the defaults and with arguments; the newest run and its last checkpoint; a recipe that
does more than it reads is refused."""
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("run_recipe", REPO / "tools/run_recipe.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

W4, G4, W2 = "mp4_rl/skills/walker/recipes/sku4q", "mp4_rl/skills/getup/recipes/sku4q", "mp4_rl/skills/walker/recipes/sku2"
RECIPES = ([f"{W4}/{n}.sh" for n in ("start_flat", "start_rough", "step1", "step2", "step3", "step4", "step5")]
           + [f"{G4}/start.sh", f"{G4}/finetune.sh"] + [f"{W2}/step{n}.sh" for n in (1, 2, 3, 4)])
RUNS = {"walker_sku4q_start_flat": "start_flat", "walker_sku4q_start_rough": "start_rough", "getup_sku4q_start": "getup_start",
        **{f"walker_sku4q_step{n}": f"step{n}" for n in (1, 2, 3, 4)}, **{f"walker_step{n}": f"step{n}" for n in (1, 2, 3)}}
needs_sh = pytest.mark.skipif(shutil.which("sh") is None or os.name == "nt", reason="compares with sh")


def _runs(root: Path) -> None:
    """Two runs of every stage, the older with the higher iteration: the newest run's last checkpoint is wanted."""
    for folder, tag in RUNS.items():
        for stamp, iters in (("20270101_000000", (50, 99999)), ("20270102_000000", (950, 1000, 10000, 9999))):
            d = root / "runs" / folder / f"{stamp}_s1_{tag}"
            d.mkdir(parents=True)
            for k in iters:
                (d / f"model_{k}.pt").write_bytes(b"")


def _sh(cwd: Path, rel: str, *args, **env):
    dump = cwd / "argv"
    dump.unlink(missing_ok=True)
    stub = cwd / "py"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH" "$WANDB_MODE" "${MUJOCO_GL-unset}" > ' + f'{cwd}/env\n'
                    f'for a in "$@"; do printf "%s\\n" "$a"; done > {dump}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    clean = {k: v for k, v in os.environ.items() if k not in ("ENVS", "OUT", "ANCHOR", "EXTRA", "MUJOCO_GL")}
    r = subprocess.run(["sh", str(REPO / rel), *args], cwd=cwd, capture_output=True, text=True,
                       env={**clean, "PYTHON": str(stub), **env})
    return r, (dump.read_text().splitlines() if dump.exists() else None)


@needs_sh
@pytest.mark.parametrize("rel", RECIPES)
@pytest.mark.parametrize("case", ["defaults", "arguments", "environment"])
def test_the_command_line_is_the_shells(tmp_path, monkeypatch, rel, case):
    _runs(tmp_path)
    monkeypatch.chdir(tmp_path)
    args, env = {"defaults": ((), {}),
                 "arguments": (("7", "some dir/model_5.pt", "123")[:3 if "PARENT" in (REPO / rel).read_text() else 0]
                               or ("7", "123"), {}),
                 "environment": (("", ""), {"ENVS": "64", "OUT": "runs/quick x", "EXTRA": "--lr0 5e-4  --seed 3",
                                            "ANCHOR": "an/anchor.pt"})}[case]
    r, want = _sh(tmp_path, rel, *args, **env)
    assert r.returncode == 0, r.stderr
    got, changes = rr.command(REPO / rel, list(args), env)
    assert got == want
    assert changes["PYTHONPATH"] == str(tmp_path) and changes["WANDB_MODE"] == "disabled"
    if sys.platform.startswith("linux"):
        assert changes["MUJOCO_GL"] == "egl"
        assert (tmp_path / "env").read_text().splitlines() == [str(tmp_path), "disabled", "egl"]


@needs_sh
@pytest.mark.parametrize("rel", [r for r in RECIPES if "start_flat" not in r and "/start.sh" not in r and "sku2/step1" not in r])
def test_without_a_run_to_resume_it_stops_as_the_shell_does(tmp_path, monkeypatch, capsys, rel):
    monkeypatch.chdir(tmp_path)
    r, argv = _sh(tmp_path, rel)
    assert r.returncode == 2 and argv is None
    with pytest.raises(SystemExit) as e:
        rr.command(REPO / rel, [], {})
    assert e.value.code == 2 and capsys.readouterr().err == r.stderr


def test_the_newest_run_and_its_last_checkpoint(tmp_path, monkeypatch):
    _runs(tmp_path)
    monkeypatch.chdir(tmp_path)
    got, _ = rr.command(REPO / f"{W4}/step1.sh", [], {})
    start = "runs/walker_sku4q_start_rough/20270102_000000_s1_start_rough/model_10000.pt"
    assert got[got.index("--resume") + 1] == got[got.index("--anchor") + 1] == start
    got, _ = rr.command(REPO / f"{W4}/step5.sh", ["-", "", "20"], {})             # '-' or '': the default
    parent = "runs/walker_sku4q_step4/20270102_000000_s1_step4/model_10000.pt"
    assert got[got.index("--resume") + 1] == got[got.index("--anchor") + 1] == parent
    assert got[got.index("--iters") + 1] == "20" and got[:3] == ["-B", "-m", "mp4_rl.skills.walker.train"]


def test_the_4qs_start_needs_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    got, changes = rr.command(REPO / f"{W4}/start_flat.sh", [], {})
    assert "--fresh" in got and got[got.index("--robot") + 1] == "sku4q" and got[got.index("--envs") + 1] == "4096"
    assert os.path.samefile(changes["PYTHONPATH"], tmp_path)
    got, _ = rr.command(REPO / f"{G4}/start.sh", ["5"], {"ENVS": "512"})
    assert got[got.index("--seed") + 1] == "5" and got[got.index("--envs") + 1] == "512" and "--resume" not in got


def test_egl_is_for_linux_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    _, changes = rr.command(REPO / f"{W4}/start_flat.sh", [], {})
    assert "MUJOCO_GL" not in changes


def test_a_recipe_that_does_more_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(rr.Unsupported):
        rr.command(REPO / "mp4_rl/skills/walker/recipes/sku1/finetune.sh", [], {})
    assert rr.main([str(REPO / "mp4_rl/skills/walker/recipes/sku1/finetune.sh")]) == 3
    assert "run this recipe with sh" in capsys.readouterr().err


def test_it_runs_the_trainer_with_this_python(tmp_path, monkeypatch):
    """End to end with a stand-in trainer module: the interpreter, the working directory's PYTHONPATH, the exit code."""
    pkg = tmp_path / "mp4_rl" / "skills" / "walker"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "mp4_rl", tmp_path / "mp4_rl" / "skills", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "train.py").write_text("import json, os, sys\n"
                                  "json.dump({'argv': sys.argv[1:], 'gl': os.environ.get('MUJOCO_GL'),\n"
                                  "           'wandb': os.environ['WANDB_MODE']}, open('ran.json', 'w'))\nsys.exit(7)\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON", raising=False)
    monkeypatch.setenv("ENVS", "8")
    assert rr.main([str(REPO / f"{W4}/start_flat.sh"), "3", "4"]) == 7
    import json
    ran = json.loads((tmp_path / "ran.json").read_text())
    assert ran["argv"][0] == "--fresh" and ran["wandb"] == "disabled"
    assert ran["argv"][ran["argv"].index("--envs") + 1] == "8" and ran["argv"][ran["argv"].index("--iters") + 1] == "4"
