"""``tools/train_sku4q.py`` (the 4Q's whole training in one command) with stand-in trainers: the order of the stages,
what each resumes and is anchored to, the logs and the exports, a finished stage skipped and a failed one run again."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("train_sku4q", REPO / "tools/train_sku4q.py")
t4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t4)

TRAINER = '''import json, os, sys, time
from pathlib import Path
a = sys.argv[1:]
get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
calls = Path("calls.jsonl")
n = len(calls.read_text().splitlines()) if calls.exists() else 0
rec = {"module": __spec__.name, "resume": get("--resume"), "anchor": get("--anchor"), "fresh": "--fresh" in a,
       "envs": get("--envs"), "iters": get("--iters"), "seed": get("--seed"), "out": get("--out"), "tag": get("--tag"),
       "robot": get("--robot"), "pythonpath": os.environ.get("PYTHONPATH"), "gl": os.environ.get("MUJOCO_GL")}
with open(calls, "a") as f: f.write(json.dumps(rec) + "\\n")
if os.environ.get("FAIL_AT") == get("--tag"):
    print("boom"); sys.exit(9)
start = int(Path(rec["resume"]).stem.split("_")[1]) if rec["resume"] else 0
run = Path(rec["out"]) / f"2027010{n % 9 + 1}_00000{n}_s{rec['seed']}_{rec['tag']}"
run.mkdir(parents=True)
for k in (start, start + int(rec["iters"]) - 1 + (0 if rec["resume"] else 0)):
    (run / f"model_{k}.pt").write_bytes(b"")
print("RUN_DIR", run)
'''
TOOL = '''import json, sys
from pathlib import Path
with open("calls.jsonl", "a") as f: f.write(json.dumps({"module": __spec__.name, "argv": sys.argv[1:]}) + "\\n")
if "export" in __spec__.name: Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A working directory with stand-ins for the trainers, the exporter and the runner's check."""
    for pkg, mods in {"mp4_rl": (), "mp4_rl/skills": (), "mp4_rl/skills/walker": ("train",), "mp4_rl/skills/getup": ("train",),
                      "mp4_rl/common": ("export",), "mp4_rl/deploy": ("runner",)}.items():
        d = tmp_path / pkg
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").write_text("")
        for m in mods:
            (d / f"{m}.py").write_text(TRAINER if m == "train" else TOOL)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(t4, "__file__", str(tmp_path / "check.py"))       # the child's --check: a stand-in too
    (tmp_path / "check.py").write_text("import sys\nprint('CHECKED', sys.argv[2])\n")
    for k in ("PYTHON", "ENVS", "OUT", "ANCHOR", "EXTRA", "FAIL_AT"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def calls(repo):
    return [json.loads(line) for line in (repo / "calls.jsonl").read_text().splitlines()]


def test_the_whole_chain(repo, capsys):
    assert t4.main([]) == 0
    c = calls(repo)
    train = [x for x in c if x["module"].endswith(".train")]
    assert [x["tag"] for x in train] == ["start_flat", "start_rough", "step1", "step2", "step3", "step4", "step5",
                                         "getup_start", "getup_sku4q"]
    assert all(x["robot"] == "sku4q" and Path(x["pythonpath"]).samefile(repo) for x in train)
    by = {x["tag"]: x for x in train}
    last = {tag: t4.finished(Path(x["out"])) for tag, x in by.items()}
    assert by["start_flat"]["fresh"] and by["start_flat"]["resume"] is None and by["getup_start"]["resume"] is None
    assert last["start_flat"].endswith("_start_flat/model_2999.pt")          # 3000 iterations from 0
    for tag, parent in (("start_rough", "start_flat"), ("step1", "start_rough"), ("step2", "step1"), ("step3", "step2"),
                        ("step4", "step3"), ("step5", "step4"), ("getup_sku4q", "getup_start")):
        assert by[tag]["resume"] == last[parent], tag
    assert [by[f"step{n}"]["anchor"] for n in (1, 2, 3, 4)] == [last["start_rough"]] * 4
    assert by["step5"]["anchor"] == last["step4"] and by["start_rough"]["anchor"] is None
    # each recipe's own size and seed, and its folder under runs/
    assert (by["start_flat"]["envs"], by["step1"]["envs"], by["getup_start"]["envs"]) == ("4096", "1024", "2048")
    assert by["step5"]["out"] == "runs/walker_sku4q_step5" and by["getup_sku4q"]["seed"] == "71"
    # the exports and their checks, after each policy's last stage
    tools = [x for x in c if not x["module"].endswith(".train")]
    assert [x["module"] for x in tools] == ["mp4_rl.common.export"] * 2
    assert tools[0]["argv"] == [last["step5"], "runs/exports/sku4q_walker"]
    assert tools[1]["argv"] == [last["getup_sku4q"], "runs/exports/sku4q_getup"]
    assert "CHECKED runs/exports/sku4q_walker" in (repo / "runs/logs/walker_export.log").read_text()
    assert "RUN_DIR" in (repo / "runs/logs/walker_step3.log").read_text()
    assert "all done" in capsys.readouterr().out
    # again: nothing is trained twice
    assert t4.main(["--no-export"]) == 0
    assert len(calls(repo)) == len(c) and capsys.readouterr().out.count("already done") == 9


def test_a_failed_stage_stops_the_chain_and_is_run_again(repo, monkeypatch, capsys):
    monkeypatch.setenv("FAIL_AT", "step2")
    with pytest.raises(SystemExit) as e:
        t4.main(["--only", "walker"])
    assert "walker step2 failed (exit 9)" in str(e.value)
    assert [x["tag"] for x in calls(repo)] == ["start_flat", "start_rough", "step1", "step2"]
    assert "boom" in (repo / "runs/logs/walker_step2.log").read_text()
    monkeypatch.delenv("FAIL_AT")
    assert t4.main(["--only", "walker"]) == 0
    tags = [x.get("tag") for x in calls(repo) if x["module"].endswith(".train")]
    assert tags == ["start_flat", "start_rough", "step1", "step2", "step2", "step3", "step4", "step5"]
    by = {x["tag"]: x for x in calls(repo) if x.get("tag")}
    assert by["step3"]["resume"] == t4.finished(Path("runs/walker_sku4q_step2"))


def test_the_trial_is_small_and_apart(repo):
    assert t4.main(["--trial", "--only", "getup"]) == 0
    c = calls(repo)
    train = [x for x in c if x["module"].endswith(".train")]
    assert [(x["envs"], x["iters"]) for x in train] == [("64", "5")] * 2
    assert train[0]["out"] == "runs/trial_all/getup_sku4q_start" and train[1]["resume"].endswith("model_4.pt")
    assert c[-1]["argv"][1] == "runs/trial_all/exports/sku4q_getup"
    assert not (repo / "runs" / "getup_sku4q").exists()


@pytest.mark.parametrize("skill", ["walker", "getup"])
def test_the_check_passes_the_4qs_policies_and_fails_another_robots(skill, capsys):
    assert t4.main(["--check", str(REPO / f"mp4_rl/skills/{skill}/policies/sku4q")]) == 0
    assert "FAIL" not in capsys.readouterr().out
    assert t4.main(["--check", str(REPO / f"mp4_rl/skills/{skill}/policies/sku1")]) == 1
    out = capsys.readouterr().out
    assert "robot: FAIL" in out and "fixtures: ok" in out


def test_max_envs_lowers_only_the_larger_stages(repo):
    assert t4.main(["--max-envs", "2048", "--no-export"]) == 0
    by = {x["tag"]: x["envs"] for x in calls(repo)}
    assert (by["start_flat"], by["start_rough"], by["step1"], by["getup_start"], by["getup_sku4q"]) == (
        "2048", "2048", "1024", "2048", "1536")


def test_it_wants_the_repository_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="repository root"):
        t4.main([])
