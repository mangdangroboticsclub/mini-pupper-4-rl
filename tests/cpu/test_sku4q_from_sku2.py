"""The Mini Pupper 4Q's second route (``recipes/sku4q/from_sku2.sh``, ``tools/train_sku4q_from_sku2.py``): the SKU1's
fine-tunes on the 4Q's plant from the SKU2's checkpoints. The recipes' flags against the SKU1's, what they resume and
are anchored to, and the tool with stand-in trainers."""
import importlib.util
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rr, tool = _load("run_recipe"), _load("train_sku4q_from_sku2")
from test_train_sku4q import TOOL, TRAINER  # noqa: E402  (the stand-in trainer, exporter and check)

EXPORT = '''import json, sys
from pathlib import Path
with open("calls.jsonl", "a") as f: f.write(json.dumps({"module": __spec__.name, "argv": sys.argv[1:]}) + "\\n")
out = Path(sys.argv[3] if sys.argv[1] == "--from-policy" else sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
(out / "policy.npz").write_bytes(b"")
'''
WALKER, GETUP = "mp4_rl/skills/walker/recipes", "mp4_rl/skills/getup/recipes"
PLANT = ("--robot", "--masses-json", "--out", "--tag", "--resume", "--anchor", "--attachment-lidar", "--getup-attachment")


def _flags(argv, module):
    """The trainer's flags without the plant's, the paths and the SKU1's lidar."""
    keep, skip = [], False
    for t in argv[argv.index(module) + 1:]:
        if t.startswith("--"):
            skip = t.split("=")[0].startswith(PLANT)
        if not skip:
            keep.append(t)
    return keep


def _sh(cwd: Path, rel: str):
    if os.name == "nt" or shutil.which("sh") is None:
        pytest.skip("runs the SKU1's recipe with sh")
    stub = cwd / "py"
    stub.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done >> {cwd}/argv\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    r = subprocess.run(["sh", str(REPO / rel)], cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, "PYTHON": str(stub)})
    assert r.returncode == 0, r.stderr
    return (cwd / "argv").read_text().splitlines()


@pytest.mark.parametrize("skill,module", [("walker", "mp4_rl.skills.walker.train"), ("getup", "mp4_rl.skills.getup.train")])
def test_the_recipes_are_the_sku1s_fine_tunes_on_the_4qs_plant(tmp_path, monkeypatch, skill, module):
    monkeypatch.chdir(tmp_path)
    folder = WALKER if skill == "walker" else GETUP
    got, _ = rr.command(REPO / f"{folder}/sku4q/from_sku2.sh", [], {})
    want = _sh(tmp_path, f"{folder}/sku1/finetune.sh")
    assert _flags(got, module) == _flags(want, module)
    value = lambda k: got[got.index(k) + 1]                                     # noqa: E731
    assert (value("--robot"), value("--masses-json")) == ("sku4q", "sku4q_masses_424g.json")
    assert not any(t.startswith(("--attachment", "--getup-attachment")) for t in got)       # the 4Q carries no lidar
    assert value("--resume") == want[want.index("--resume") + 1]                # the SKU1's parent: a SKU2 checkpoint
    assert (REPO / value("--resume")).is_file() and (REPO / value("--resume")).with_name("config.json").is_file()
    if skill == "walker":
        assert value("--anchor") == "runs/walker_sku4q_from_sku2/anchor_sku4q"
        assert value("--out") == "runs/walker_sku4q_from_sku2" and value("--seed") == "210"
    else:
        assert value("--out") == "runs/getup_sku4q_from_sku2" and value("--seed") == "71"


def test_the_tools_parents_are_the_recipes_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for skill, name, folder, parent in tool.STAGES:
        got, _ = rr.command(REPO / f"mp4_rl/skills/{skill}/recipes/sku4q/{name}.sh", [], {})
        assert got[got.index("--resume") + 1] == parent and got[got.index("--out") + 1] == f"runs/{folder}"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for pkg, mods in {"mp4_rl": (), "mp4_rl/skills": (), "mp4_rl/skills/walker": ("train",), "mp4_rl/skills/getup": ("train",),
                      "mp4_rl/common": ("export",), "mp4_rl/deploy": ("runner",)}.items():
        d = tmp_path / pkg
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").write_text("")
        for m in mods:
            (d / f"{m}.py").write_text(TRAINER if m == "train" else EXPORT if m == "export" else TOOL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tool.t4, "__file__", str(tmp_path / "check.py"))
    (tmp_path / "check.py").write_text("import sys\nprint('CHECKED', sys.argv[2])\n")
    for k in ("PYTHON", "ENVS", "OUT", "ANCHOR", "EXTRA", "FAIL_AT"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def test_the_tool_runs_both_and_keeps_apart_from_the_other_chain(repo, capsys):
    assert tool.main([]) == 0
    c = [json.loads(line) for line in (repo / "calls.jsonl").read_text().splitlines()]
    assert c[0]["module"] == "mp4_rl.common.export"                             # the anchor first
    assert c[0]["argv"] == ["--from-policy", "mp4_rl/skills/walker/policies/sku2",
                            "runs/from_sku2/walker_sku4q_from_sku2/anchor_sku4q", "--robot", "sku4q"]
    train = [x for x in c if x["module"].endswith(".train")]
    assert [(x["tag"], x["resume"], x["out"], x["envs"], x["iters"]) for x in train] == [
        ("from_sku2", tool.STAGES[0][3], "runs/from_sku2/walker_sku4q_from_sku2", "1024", "1000"),
        ("getup_from_sku2", tool.STAGES[1][3], "runs/from_sku2/getup_sku4q_from_sku2", "1536", "1000")]
    assert train[0]["anchor"] == "runs/from_sku2/walker_sku4q_from_sku2/anchor_sku4q" and train[1]["anchor"] is None
    exports = [x["argv"] for x in c[1:] if x["module"] == "mp4_rl.common.export"]
    assert [e[1] for e in exports] == ["runs/from_sku2/exports/sku4q_walker", "runs/from_sku2/exports/sku4q_getup"]
    assert exports[0][0].endswith("_from_sku2/model_11792.pt")                  # 1000 iterations from model_10793
    assert not (repo / "runs" / "exports").exists() and not (repo / "runs" / "logs").exists()
    assert "all done" in capsys.readouterr().out
    assert tool.main(["--no-export"]) == 0                                      # again: nothing trained twice
    assert len((repo / "calls.jsonl").read_text().splitlines()) == len(c)
