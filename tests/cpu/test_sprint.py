"""The sprint on the CPU: the Grid Adaptive curriculum (``walker/sprint.py``), the action-scale tool
(``common/rescale.py``), the speed ladder's table (``walker/eval/sprint.py``), and, with the GPU packages installed, the
trainer's sprint flags and the sprint recipes' command lines."""
import json
import os
import stat
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from mp4_rl.common import rescale
from mp4_rl.skills.walker.eval import sprint as ladder
from mp4_rl.skills.walker.sprint import GridCurriculum, SprintOptions, kernel

REPO = Path(__file__).resolve().parents[2]
CKPT = {"sku1": REPO / "mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt",
        "sku2": REPO / "mp4_rl/skills/walker/checkpoints/sku2/walker/model_10793.pt"}
WIDE = (0.25, 1.0, 1.0)
THR = (0.8, 0.5)


def grid(**kw):
    d = dict(vx=(-0.3, 1.5), wz=(-3.0, 3.0), bin=(0.1, 0.5), init_vx=(-0.2, 0.3), init_wz=(-1.0, 1.0))
    d.update(kw)
    return GridCurriculum(**d)


def cell(g, vx, wz):
    i = int(torch.searchsorted(g.vx_edges, torch.tensor(vx, dtype=torch.float64), right=True)) - 1
    j = int(torch.searchsorted(g.wz_edges, torch.tensor(wz, dtype=torch.float64), right=True)) - 1
    return i * g.n_wz + j


# ------------------------------------------------------------------------------------------------ the curriculum
def test_the_grid_opens_the_cells_inside_the_initial_box():
    g = grid()
    assert (g.n_vx, g.n_wz, g.n_cells) == (18, 12, 216)
    # vx cells -0.2..0.3 (five) by wz cells -1..1 (four)
    assert int((g.weights > 0).sum()) == 20 and float(g.weights.max()) == 1.0
    e = g.extent()
    assert e["vx_max"] == pytest.approx(0.3) and e["vx_min"] == pytest.approx(-0.2) and e["wz_max"] == pytest.approx(1.0)
    assert e["area"] == pytest.approx(20 / 216)


def test_the_grid_refuses_ranges_that_are_not_whole_cells_or_an_empty_start():
    with pytest.raises(ValueError):
        grid(vx=(-0.3, 1.55))
    with pytest.raises(ValueError):
        grid(init_vx=(5.0, 6.0))


def test_commands_are_drawn_from_the_open_cells_only():
    torch.manual_seed(0)
    g = grid()
    vx, wz, c = g.sample(4000)
    assert vx.dtype == torch.float32 and c.dtype == torch.long
    assert float(vx.min()) >= -0.2 - 1e-6 and float(vx.max()) <= 0.3 + 1e-6
    assert float(wz.abs().max()) <= 1.0 + 1e-6
    assert bool((g.weights.flatten()[c] > 0).all())
    # each command lies inside the cell it is recorded under
    i, j = c // g.n_wz, c % g.n_wz
    assert bool(((vx >= g.vx_edges[i] - 1e-6) & (vx <= g.vx_edges[i + 1] + 1e-6)).all())
    assert bool(((wz >= g.wz_edges[j] - 1e-6) & (wz <= g.wz_edges[j + 1] + 1e-6)).all())
    assert len(c.unique()) == 20           # every open cell is drawn


def test_a_success_opens_the_four_neighbours_and_nothing_else():
    g = grid()
    c = cell(g, 0.25, 0.25)                # the fastest open forward cell
    n = g.update(torch.tensor([c]), torch.tensor([0.9]), torch.tensor([0.6]), THR)
    assert n == 1
    assert g.weights.flatten()[cell(g, 0.35, 0.25)] == pytest.approx(0.2)      # one cell faster: opened by ``step``
    assert g.weights.flatten()[cell(g, 0.45, 0.25)] == 0.0                    # two cells faster: still closed
    assert g.weights.flatten()[cell(g, 0.35, 0.75)] == 0.0                    # the diagonal: not a neighbour
    assert g.extent()["vx_max"] == pytest.approx(0.4)
    assert int((g.weights > 0).sum()) == 21
    assert float(g.weights.max()) == 1.0                                      # weights stop at 1


def test_a_poorly_tracked_command_or_a_fall_opens_nothing():
    g = grid()
    c = torch.tensor([cell(g, 0.25, 0.25)] * 3)
    lin, ang = torch.tensor([0.79, 0.95, 0.95]), torch.tensor([0.9, 0.49, 0.9])
    assert g.update(c, lin, ang, THR, fell=torch.tensor([False, False, True])) == 0
    assert int((g.weights > 0).sum()) == 20
    s = g.stats()
    assert (s["judged"], s["success"]) == (3.0, 0.0) and s["fell"] == pytest.approx(1 / 3)
    assert g.stats()["judged"] == 0.0                                         # the block restarts
    assert float(g.trials.sum()) == 3.0 and float(g.successes.sum()) == 0.0


def test_repeated_successes_fill_a_cell_and_walk_the_frontier_one_cell_at_a_time():
    g = grid()
    for k in range(5):
        g.update(torch.tensor([cell(g, 0.25, 0.25)]), torch.tensor([0.9]), torch.tensor([0.9]), THR)
    assert g.weights.flatten()[cell(g, 0.35, 0.25)] == pytest.approx(1.0)
    # a success several times in one call counts once for a neighbour
    g2 = grid()
    c = torch.tensor([cell(g2, 0.25, 0.25)] * 4)
    g2.update(c, torch.full((4,), 0.9), torch.full((4,), 0.9), THR)
    assert g2.weights.flatten()[cell(g2, 0.35, 0.25)] == pytest.approx(0.2)
    # the frontier moves one cell per success: 1.2 m/s takes nine more
    g3 = grid()
    v = 0.25
    while g3.extent()["vx_max"] < 1.2 - 1e-6:
        g3.update(torch.tensor([cell(g3, v, 0.25)]), torch.tensor([0.9]), torch.tensor([0.9]), THR)
        v += 0.1
    assert v == pytest.approx(0.25 + 0.9)


def test_the_grids_edges_do_not_wrap():
    g = grid(init_vx=(1.4, 1.5), init_wz=(2.5, 3.0))                          # the corner cell only
    assert int((g.weights > 0).sum()) == 1
    g.update(torch.tensor([cell(g, 1.45, 2.75)]), torch.tensor([0.9]), torch.tensor([0.9]), THR)
    assert int((g.weights > 0).sum()) == 3                                    # two neighbours exist
    assert g.weights[0].sum() == 0 and g.weights[:, 0].sum() == 0             # nothing at the opposite edges


def test_a_saved_grid_starts_a_later_run(tmp_path):
    g = grid()
    g.update(torch.tensor([cell(g, 0.25, 0.25)]), torch.tensor([0.9]), torch.tensor([0.9]), THR)
    g.save(tmp_path / "grid.json")
    d = json.loads((tmp_path / "grid.json").read_text())
    assert d["vx_max"] == pytest.approx(0.4) and len(d["weights"]) == 18 and len(d["weights"][0]) == 12
    h = SprintOptions(grid_json=str(tmp_path / "grid.json")).grid()
    assert torch.allclose(h.weights, g.weights, atol=1e-3)
    with pytest.raises(ValueError):
        grid(bin=(0.2, 0.5), vx=(-0.2, 1.4), init_vx=(-0.2, 0.4)).load(tmp_path / "grid.json")


def test_the_kernel_and_the_options_checks():
    assert float(kernel(torch.tensor(0.0), 0.15)) == 1.0
    assert float(kernel(torch.tensor(0.15 ** 2), 0.15)) == pytest.approx(0.3679, abs=1e-4)
    # threshold 0.8 at width 0.15 m/s: a mean error of about 0.07 m/s
    assert float(kernel(torch.tensor(0.07 ** 2), 0.15)) == pytest.approx(0.804, abs=2e-3)
    o = SprintOptions(vx=[-0.3, 1.5])
    assert o.vx == (-0.3, 1.5) and o.share == 0.6 and o.thresholds == (0.8, 0.5)
    for bad in (dict(share=0.0), dict(share=1.5), dict(thresholds=(0.8, 1.0)), dict(std=(0.0, 0.5)),
                dict(base_sink=10.0), dict(step=0.0), dict(vx=(0.0, 1.0, 2.0))):
        with pytest.raises(ValueError):
            SprintOptions(**bad)


# ------------------------------------------------------------------------------------------------ the action scale
@pytest.mark.parametrize("robot", ["sku1", "sku2"])
def test_a_rescaled_checkpoint_gives_the_same_targets_and_values(robot):
    ck = torch.load(CKPT[robot], map_location="cpu", weights_only=False)
    opts = json.loads((CKPT[robot].parent / "config.json").read_text())["task"]["options"]
    out, note = rescale.rescale_checkpoint(ck, opts["action_scale"], WIDE, int(opts["history"]))
    d = rescale.check(ck, out, opts["action_scale"], WIDE, int(opts["history"]))
    assert d["target_rad"] < 1e-9 and d["value"] < 1e-9 and note == "rescaled"
    a0, a1 = ck["actor_state_dict"], out["actor_state_dict"]
    k = torch.tensor([1.0, 0.5, 0.5] * 4)
    assert torch.allclose(a1["distribution.std_param"], a0["distribution.std_param"] * k)     # the same noise in rad
    assert torch.allclose(a1["mlp.6.weight"], a0["mlp.6.weight"] * k[:, None])
    assert torch.equal(a1["mlp.2.weight"], a0["mlp.2.weight"]) and out["iter"] == ck["iter"]
    # only the previous-action columns of the first layers change: 12 per history frame, at the end of the 450
    changed = (a1["mlp.0.weight"] != a0["mlp.0.weight"]).any(0).nonzero().flatten()
    hip_knee = [330 + 12 * f + i for f in range(10) for i in range(12) if i % 3]
    assert changed.tolist() == hip_knee
    cc = (out["critic_state_dict"]["mlp.0.weight"] != ck["critic_state_dict"]["mlp.0.weight"]).any(0).nonzero()
    assert cc.flatten().tolist() == [33 + i for i in range(12) if i % 3]
    # the source is left as it was, and Adam's second moments stay positive
    assert torch.equal(ck["actor_state_dict"]["mlp.6.weight"], a0["mlp.6.weight"])
    assert all(bool((s["exp_avg_sq"] >= 0).all()) for s in out["optimizer_state_dict"]["state"].values())


def test_the_rescale_tool_writes_a_parent_a_trainer_can_resume(tmp_path, capsys):
    rescale.main([str(CKPT["sku1"]), str(tmp_path / "start"), "--action-scale", "0.25", "1.0", "1.0"])
    assert "RESCALED" in capsys.readouterr().out
    cfg = json.loads((tmp_path / "start" / "config.json").read_text())
    o = cfg["task"]["options"]
    assert o["action_scale"] == [0.25, 1.0, 1.0] * 4 and o["history"] == 10 and o["robot"] == "sku1"
    assert cfg["rescaled"]["from"] == "model_11792.pt" and cfg["rescaled"]["old_action_scale"] == [0.25, 0.5, 0.5] * 4
    ck = torch.load(tmp_path / "start" / "model_11792.pt", map_location="cpu", weights_only=True)
    assert ck["iter"] == 11792 and ck["infos"]["env_state"]["common_step_counter"] > 0
    with pytest.raises(SystemExit):
        rescale.main([str(CKPT["sku1"]), str(tmp_path / "bad"), "--action-scale", "0.25", "1.0"])
    with pytest.raises(ValueError):
        rescale.scale12([0.25, -1.0, 1.0])


def test_a_scale_beyond_the_band_is_noted(tmp_path, capsys):
    rescale.main([str(CKPT["sku1"]), str(tmp_path / "wide"), "--action-scale", "0.25", "1.2", "1.0"])
    assert "exceeds the walking band" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ the speed ladder
def test_the_ladders_table():
    speeds, per = (0.4, 0.8, 1.2), 2
    vx = torch.tensor([0.39, 0.74, 0.60, 0.41, 0.78, 0.70])       # robot i runs speeds[i % 3]
    zero = torch.zeros(6)
    fell = torch.tensor([False, False, False, False, False, True])
    res = ladder.summarise(speeds, per, vx, zero, zero, torch.full((6,), 0.2), fell)
    r = res["rows"]
    assert [x["command"] for x in r] == [0.4, 0.8, 1.2] and [x["falls"] for x in r] == [0, 0, 1]
    assert r[0]["speed"] == pytest.approx(0.40) and r[1]["ratio"] == pytest.approx(0.95)
    assert r[2]["speed"] == pytest.approx(0.60)                   # the robot that fell is left out of the mean
    assert res["top_speed"] == pytest.approx(0.76)                # the fastest speed on a command without a fall
    assert res["top_tracked"] == 0.8
    assert "top speed without a fall 0.760 m/s" in ladder.table(res)


# ------------------------------------------------------------------------------------------------ the trainer
def _trainer():
    pytest.importorskip("mjlab")
    pytest.importorskip("rsl_rl")
    from mp4_rl.skills.walker import train as tw
    return tw


SRC = {"action_scale": [0.25, 1.0, 1.0] * 4, "history": 10}


def test_the_trainer_has_no_sprint_unless_asked():
    tw = _trainer()
    a = tw.build_parser().parse_args(["--resume", "/x/model_1.pt"])
    assert tw.sprint_options(a) is None and a.device == "cuda:0" and a.std_floor is None
    o = tw.walker_options(a, SRC, 0)
    assert o.tile == 1.6 and "sprint" not in o.__dict__           # the walker's options are as they were
    for flags in (["--sprint-vx", "-0.3", "1.5"], ["--base-sink", "-500"], ["--track-lin-std", "0.2"]):
        with pytest.raises(SystemExit):
            tw.sprint_options(tw.build_parser().parse_args(["--resume", "/x/model_1.pt", *flags]))


def test_the_trainers_sprint_flags():
    tw = _trainer()
    a = tw.build_parser().parse_args(
        ["--resume", "/x/model_1.pt", "--sprint-share", "0.5", "--sprint-vx", "-0.2", "1.2", "--sprint-bin", "0.1",
         "0.5", "--sprint-init-vx", "0", "0.3", "--sprint-thresholds", "0.7", "0.4", "--sprint-std", "0.2", "0.6",
         "--sprint-settle", "0.5", "--sprint-min", "2", "--sprint-step", "1.0", "--base-sink", "-300",
         "--track-lin-std", "0.2", "--terrain", "flat", "--tile", "30", "--device", "cpu", "--std-floor", "0.1"])
    s = tw.sprint_options(a)
    assert (s.share, s.vx, s.bin, s.init_vx, s.thresholds, s.std) == (0.5, (-0.2, 1.2), (0.1, 0.5), (0.0, 0.3),
                                                                      (0.7, 0.4), (0.2, 0.6))
    assert (s.settle_s, s.min_s, s.step, s.base_sink, s.track_lin_std, s.track_ang_std) == (0.5, 2.0, 1.0, -300.0, 0.2,
                                                                                            0.25)
    assert s.wz == (-3.0, 3.0) and s.grid().n_vx == 14
    o = tw.walker_options(a, SRC, 0)
    assert (o.terrain, o.tile, o.stair_exit) == ("flat", 30.0, False) and tuple(o.action_scale) == tuple(SRC["action_scale"])
    with pytest.raises(SystemExit):
        tw.sprint_options(tw.build_parser().parse_args(["--resume", "/x/m.pt", "--sprint-share", "1.5"]))
    with pytest.raises(SystemExit):
        tw.sprint_options(tw.build_parser().parse_args(["--resume", "/x/m.pt", "--sprint-share", "0.5",
                                                         "--sprint-vx", "0", "1.05"]))


def test_a_sprint_needs_the_omni_mix():
    _trainer()
    from mp4_rl.skills.walker.task import WalkerOptions, make_walker_env_cfg
    with pytest.raises(ValueError):
        make_walker_env_cfg(WalkerOptions(num_envs=2, terrain="flat", omni_mix=None), SprintOptions())


def _recipe(tmp_path, robot, *args, **env):
    """A sprint recipe's command lines, captured by a stand-in interpreter (one line per call)."""
    dump = tmp_path / "calls.txt"
    stub = tmp_path / "py"
    stub.write_text(f'#!/bin/sh\nfor a in "$@"; do printf "%s\\037" "$a"; done >> {dump}\nprintf "\\n" >> {dump}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    subprocess.run(["sh", str(REPO / f"mp4_rl/skills/walker/recipes/{robot}/sprint.sh"), *args], check=True, cwd=REPO,
                   env={**os.environ, "PYTHON": str(stub), **env})
    return [line.split("\037")[:-1] for line in dump.read_text().splitlines()]


@pytest.mark.parametrize("robot,ckpt", [("sku1", "model_11792.pt"), ("sku2", "model_10793.pt")])
def test_the_sprint_recipes_command_lines(tmp_path, robot, ckpt):
    tw = _trainer()
    out = tmp_path / "out"
    calls = _recipe(tmp_path, robot, OUT=str(out))
    # first the parent in the wide action scale, then the trainer resuming it
    assert len(calls) == 2
    r = calls[0]
    assert r[r.index("mp4_rl.common.rescale") + 1:] == [
        f"mp4_rl/skills/walker/checkpoints/{robot}/walker/{ckpt}", f"{out}/start", "--action-scale", "0.25", "1.0", "1.0"]
    argv = calls[1][calls[1].index("mp4_rl.skills.walker.train") + 1:]
    a = tw.build_parser().parse_args(argv)
    assert a.resume == f"{out}/start/{ckpt}" and a.anchor == f"mp4_rl/skills/walker/policies/{robot}"
    assert (a.iters, a.envs, a.seed, a.terrain, a.tile) == (3000, 2048, {"sku1": 310, "sku2": 311}[robot], "flat", 30.0)
    assert tuple(a.anchor_range) == (0.20, 0.20, 2.0, 1.0) and a.std_floor == 0.10 and a.entropy_coef == 0.01
    s = tw.sprint_options(a)
    assert (s.share, s.vx, s.wz, s.bin, s.init_vx, s.init_wz) == (0.6, (-0.3, 1.5), (-3.0, 3.0), (0.1, 0.5),
                                                                  (-0.2, 0.3), (-1.0, 1.0))
    assert (s.thresholds, s.std, s.base_sink, s.grid_json) == ((0.8, 0.5), (0.15, 0.5), -500.0, None)
    o = tw.walker_options(a, SRC, 0)
    assert o.robot == robot and o.limits and o.stand_offset_abd_deg == 12.0 and o.attachment is None
    assert o.friction_range == (0.3, 2.0) and o.push_range == (0.0, 0.4) and o.topple_range is None
    assert o.leg_leg_contacts == (robot == "sku1")
    # the walker's mix stays beside the sprint, and its commands keep the walker's ranges
    from mp4_rl.skills.walker import task as wtask
    assert wtask.mix_shares(o) == (0.20, 0.25, 0.40, 0.05, 0.10) and o.fwd_vx_range == (0.12, 0.20)


def test_a_sprint_recipe_continues_a_run_from_its_grid(tmp_path):
    tw = _trainer()
    calls = _recipe(tmp_path, "sku1", "7", "runs/x/model_13000.pt", "500", OUT=str(tmp_path / "o"), ENVS="64",
                    GRID="runs/x/sprint_grid.json", EXTRA="--device cpu")
    assert len(calls) == 1                                        # a given parent is not rescaled
    a = tw.build_parser().parse_args(calls[0][calls[0].index("mp4_rl.skills.walker.train") + 1:])
    assert (a.resume, a.seed, a.iters, a.envs, a.device) == ("runs/x/model_13000.pt", 7, 500, 64, "cpu")
    assert a.sprint_grid == "runs/x/sprint_grid.json"


def test_the_rescaled_actor_is_the_trainers_rescaled_anchor(tmp_path):
    """``common.rescale`` and the trainer's own anchor rescaling (``walker.train.npz_to_checkpoint``, from the policy
    exported from the same checkpoint) give the same network: one layout of the previous-action inputs."""
    tw = _trainer()
    ck = torch.load(CKPT["sku1"], map_location="cpu", weights_only=False)
    out, _ = rescale.rescale_checkpoint(ck, [0.25, 0.5, 0.5] * 4, WIDE, 10)
    anchor = tw.npz_to_checkpoint(REPO / "mp4_rl/skills/walker/policies/sku1", np.tile(WIDE, 4), tmp_path / "a.pt")
    sd = torch.load(anchor, map_location="cpu", weights_only=False)["actor_state_dict"]
    for key, v in sd.items():
        assert torch.allclose(v, out["actor_state_dict"][key], atol=1e-6), key


def _launcher():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sprint_launcher", REPO / "mp4_rl/skills/walker/recipes/sprint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("robot", ["sku1", "sku2"])
def test_the_shell_free_launcher_gives_the_recipes_command_lines(tmp_path, robot):
    """``recipes/sprint.py`` (for Windows) and ``recipes/<robot>/sprint.sh`` build the same two command lines."""
    L = _launcher()
    out = str(tmp_path / "out")
    calls = _recipe(tmp_path, robot, OUT=out)
    rescale, train = L.commands(L.build_parser().parse_args([robot, "--out", out]))
    assert rescale == calls[0][calls[0].index("mp4_rl.common.rescale") + 1:]
    assert train == calls[1][calls[1].index("mp4_rl.skills.walker.train") + 1:]
    # continuing a run: a given parent, a grid, the other settings and extra flags
    (tmp_path / "calls.txt").unlink()
    calls = _recipe(tmp_path, robot, "7", "runs/x/model_13000.pt", "500", OUT=out, ENVS="64", ANCHOR="a/b",
                    GRID="runs/x/sprint_grid.json", EXTRA="--device cpu")
    rescale, train = L.commands(L.build_parser().parse_args(
        [robot, "--seed", "7", "--parent", "runs/x/model_13000.pt", "--iters", "500", "--out", out, "--envs", "64",
         "--anchor", "a/b", "--grid", "runs/x/sprint_grid.json"]), extra=["--device", "cpu"])
    assert rescale is None and len(calls) == 1
    assert train == calls[0][calls[0].index("mp4_rl.skills.walker.train") + 1:]


def test_the_heading_options():
    o = SprintOptions(heading_share=0.5, heading_weight=2.0)
    assert (o.heading_share, o.heading_weight, o.heading_std) == (0.5, 2.0, 0.10)
    assert SprintOptions().heading_share == 0.0 and SprintOptions().heading_weight == 0.0
    for bad in (dict(heading_share=1.5), dict(heading_std=0.0), dict(heading_weight=-1.0),
                dict(heading_weight=2.0)):                  # a weight without held commands pays nothing: refused
        with pytest.raises(ValueError):
            SprintOptions(**bad)
    tw = _trainer()
    a = tw.build_parser().parse_args(["--resume", "/x/m.pt", "--sprint-share", "0.6", "--sprint-heading-share", "0.5",
                                      "--sprint-heading-weight", "2", "--sprint-heading-std", "0.08"])
    s = tw.sprint_options(a)
    assert (s.heading_share, s.heading_weight, s.heading_std) == (0.5, 2.0, 0.08)
    with pytest.raises(SystemExit):                          # a sprint flag without --sprint-share
        tw.sprint_options(tw.build_parser().parse_args(["--resume", "/x/m.pt", "--sprint-heading-share", "0.5"]))


def test_the_ladders_straightness_columns():
    speeds, per = (0.5, 0.7), 2
    z = torch.zeros(4)
    lat = torch.tensor([0.10, -0.30, -0.20, 0.50])               # robot i runs speeds[i % 2]
    along = torch.tensor([2.0, 3.0, 2.0, 3.0])
    dpsi = torch.tensor([0.05, -0.10, 0.0, 0.20])
    res = ladder.summarise(speeds, per, torch.tensor([0.5, 0.7, 0.5, 0.7]), z, z, z, torch.zeros(4, dtype=torch.bool),
                           lat, along, dpsi)
    r0, r1 = res["rows"]
    assert r0["off_line_m"] == pytest.approx(0.15) and r0["off_line_max_m"] == pytest.approx(0.2)
    assert r1["off_line_m"] == pytest.approx(0.4) and r1["off_line_per_m"] == pytest.approx(0.133, abs=1e-3)
    assert r1["heading_max_deg"] == pytest.approx(11.5, abs=0.1)
    assert "0.400/0.500" in ladder.table(res)
    assert "off_line_m" not in ladder.summarise(speeds, per, z, z, z, z, torch.zeros(4, dtype=torch.bool))["rows"][0]


# ------------------------------------------------------------------------------------------------ the shipped sprint
SPRINT_POLICY = REPO / "mp4_rl/skills/walker/policies/sku1_sprint"
SPRINT_CKPT = REPO / "mp4_rl/skills/walker/checkpoints/sku1/sprint"


def test_the_shipped_sku1_sprint_is_a_walking_policy_of_its_checkpoint():
    import hashlib
    d = np.load(SPRINT_POLICY / "policy.npz")
    meta = json.loads(str(d["meta"]))
    assert d["W0"].shape == (128, 450) and d["W3"].shape == (12, 64)            # 45 x 10 in, 12 targets out
    assert meta["kind"] == "walk" and meta["robot"] == "sku1" and meta["history"] == 10
    assert np.allclose(d["scale"], np.tile(WIDE, 4))                            # 1.0 rad on hip and knee
    sha = hashlib.sha256((SPRINT_CKPT / "model_15790.pt").read_bytes()).hexdigest()
    assert meta["checkpoint_sha256"] == sha
    for f in ("config.json", "sku1_contract.json", "sku1_joint_limits.json", "sprint_sku1.mpxp"):
        assert (SPRINT_POLICY / f).is_file(), f
    for f in (SPRINT_POLICY / "config.json", SPRINT_CKPT / "config.json"):     # no machine's paths
        text = f.read_text()
        assert "\\\\" not in text and "/home/" not in text and "Users" not in text, f
    o = json.loads((SPRINT_CKPT / "config.json").read_text())["task"]["options"]
    assert o["robot"] == "sku1" and o["history"] == 10 and tuple(o["action_scale"][:3]) == WIDE


def test_the_shipped_sprint_grid_loads_into_the_curriculum():
    g = json.loads((SPRINT_CKPT / "sprint_grid.json").read_text())
    c = SprintOptions(grid_json=str(SPRINT_CKPT / "sprint_grid.json")).grid()
    assert c.extent()["vx_max"] == pytest.approx(g["vx_max"]) and g["vx_max"] >= 0.7
