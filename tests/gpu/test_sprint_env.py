"""The sprint in the walker's training env (``walker.task`` with ``walker.sprint.SprintOptions``): the commands drawn
from the grid, the tracking scored while they run, the judgement when they end, the log and the body-sink term. Runs on
the GPU, or (a few robots, slowly) on the CPU without one."""
import pytest
import torch

from mp4_rl.skills.walker import task as wtask
from mp4_rl.skills.walker.sprint import SPRINT_MODE, SprintOptions

N = 8
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
SCALE = (0.25, 1.0, 1.0) * 4


def make(sprint, **kw):
    from mjlab.envs import ManagerBasedRlEnv
    opt = wtask.WalkerOptions(num_envs=N, terrain="flat", tile=30.0, omni_mix="spin_up", action_scale=SCALE,
                              history=10, robot="sku1", limits=True, stand_offset_abd_deg=12.0, resample_s=(1.0, 1.0),
                              **kw)
    cfg = wtask.make_walker_env_cfg(opt, sprint)
    cfg.seed = 5
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e.reset()
    return e


@pytest.fixture(scope="module")
def env():
    # every command from the grid; judged after 0.4 s of scored time, so a 1 s command is judged at its end
    e = make(SprintOptions(share=1.0, settle_s=0.2, min_s=0.4, base_sink=-500.0))
    yield e
    e.close()


def test_sprint_commands_come_from_the_open_cells(env):
    t = env.command_manager.get_term("twist")
    cmd = env.command_manager.get_command("twist")
    assert bool((t.omni_mode == SPRINT_MODE).all()) and bool((t.sprint_cell >= 0).all())
    assert bool((cmd[:, 1] == 0).all())
    assert float(cmd[:, 0].min()) >= -0.2 - 1e-6 and float(cmd[:, 0].max()) <= 0.3 + 1e-6
    assert float(cmd[:, 2].abs().max()) <= 1.0 + 1e-6
    assert not bool(t.is_heading_env.any()) and not bool(t.is_standing_env.any())
    assert bool((t.grid.weights.flatten()[t.sprint_cell] > 0).all())
    assert "base_sink" in env.reward_manager.active_terms and "sprint" in env.curriculum_manager.active_terms


def test_commands_are_scored_after_the_settle_and_judged_when_they_end(env):
    t = env.command_manager.get_term("twist")
    zero = torch.zeros(N, 12, device=env.device)
    env.reset()
    assert float(t._sp_n.sum()) == 0.0 and float(t.grid.trials.sum()) == 0.0
    for _ in range(9):                     # 0.18 s: inside the settle
        env.step(zero)
    assert float(t._sp_n.max()) == 0.0
    cell0 = t.sprint_cell.clone()
    for _ in range(31):                    # to 0.8 s: 0.6 s scored
        env.step(zero)
    n = t._sp_n.clone()
    assert float(n.min()) >= 29.0 and float(n.max()) <= 31.0
    mean_lin, mean_ang = t._sp_lin / n, t._sp_ang / n
    assert bool(((mean_lin > 0) & (mean_lin <= 1)).all()) and bool(((mean_ang > 0) & (mean_ang <= 1)).all())
    for _ in range(15):                    # past 1 s: every command ended and was judged, new ones were drawn
        env.step(zero)
    assert float(t.grid.trials.sum()) == N
    i, j = cell0 // t.grid.n_wz, cell0 % t.grid.n_wz
    assert bool((t.grid.trials[i, j] >= 1).all())
    assert float(t._sp_n.max()) <= 5.0     # the new commands' scores start again
    # a robot standing still tracks only the commands near zero: no more successes than judged commands
    assert 0.0 <= float(t.grid.successes.sum()) <= N


def test_the_sprint_log_and_the_sink_term(env):
    out = wtask.sprint_stats(env, None)
    assert tuple(out) == wtask.SPRINT_KEYS and float(out["area"]) > 0 and float(out["vx_max"]) >= 0.3 - 1e-6
    # standing at the stand's height: not below the floor (the stand less 5 mm)
    env.reset()
    zero = torch.zeros(N, 12, device=env.device)
    for _ in range(5):
        env.step(zero)
    assert float(wtask.base_sink_l2(env, floor=0.02).max()) == 0.0
    deep = wtask.base_sink_l2(env, floor=0.20)                    # a floor above the robot: every body is below it
    assert float(deep.min()) > (0.20 - 0.09) ** 2


def test_a_share_of_the_commands_keeps_the_walkers_mix():
    from mjlab.envs import ManagerBasedRlEnv
    opt = wtask.WalkerOptions(num_envs=64, terrain="flat", tile=30.0, omni_mix="spin_up", action_scale=SCALE, history=10,
                              robot="sku1", limits=True, stand_offset_abd_deg=12.0)
    cfg = wtask.make_walker_env_cfg(opt, SprintOptions(share=0.5))
    cfg.seed = 7
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e.reset()
    t = e.command_manager.get_term("twist")
    sprint = t.omni_mode == SPRINT_MODE
    assert 16 <= int(sprint.sum()) <= 48
    assert bool((t.sprint_cell[~sprint] == -1).all()) and bool((t.sprint_cell[sprint] >= 0).all())
    assert len(t.omni_mode[~sprint].unique()) >= 3                # forward, omni walks, spins, standing, walk-and-turn
    e.close()


def test_a_share_of_the_sprint_commands_is_held_by_the_heading_loop():
    """``heading_share``: held commands run with the robot's PI loop (heading envs, wz the loop's), are not judged by
    the grid, and ``sprint_heading_hold`` pays for the heading kept on them only."""
    from mjlab.envs import ManagerBasedRlEnv
    opt = wtask.WalkerOptions(num_envs=16, terrain="flat", tile=30.0, omni_mix="spin_up", action_scale=SCALE, history=10,
                              robot="sku1", limits=True, stand_offset_abd_deg=12.0, heading_law="pi", heading_wz=0.4)
    sp = SprintOptions(share=1.0, heading_share=0.5, heading_weight=2.0, heading_std=0.1)
    cfg = wtask.make_walker_env_cfg(opt, sp)
    cfg.seed = 9
    e = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    e.reset()
    t = e.command_manager.get_term("twist")
    held = t.sprint_held.clone()
    assert 2 <= int(held.sum()) <= 14
    assert bool(t.is_heading_env[held].all()) and not bool(t.is_heading_env[~held].any())
    assert bool((t.sprint_cell[held] == -1).all()) and bool((t.sprint_cell[~held] >= 0).all())
    assert bool((t.omni_mode == SPRINT_MODE).all())
    assert "sprint_heading" in e.reward_manager.active_terms
    vx0 = e.command_manager.get_command("twist")[:, 0].clone()
    zero = torch.zeros(16, 12, device=e.device)
    for _ in range(40):
        e.step(zero)
    cmd = e.command_manager.get_command("twist")
    assert torch.allclose(cmd[:, 0], vx0)                                       # the grid's speed, kept
    assert float(cmd[held, 2].abs().max()) <= 0.4 + 1e-6                        # the loop's clip
    err = t.heading_error
    assert bool(((cmd[held, 2] != 0) | (err[held].abs() < 1e-3)).all())       # the loop answers the error
    r = wtask.sprint_heading_hold(e, std=0.1)
    assert bool((r[~held] == 0).all()) and bool(((r[held] > 0) & (r[held] <= 1)).all())
    assert torch.allclose(r[held], torch.exp(-(err[held] / 0.1) ** 2))
    e.close()
