"""The tap cost's air-time window and kicks skipped for robots told to stand."""
from types import SimpleNamespace

import torch

from mp4_rl.skills.walker.schedule import r_tap
from mp4_rl.skills.walker.task import PushKick


def _tap_env(air):
    sensor = SimpleNamespace(compute_first_contact=lambda dt: torch.ones(1, 4, dtype=torch.bool),
                             data=SimpleNamespace(last_air_time=torch.tensor([air])))
    return SimpleNamespace(scene={"feet_contact": sensor}, step_dt=0.02)


def test_a_tap_needs_more_air_than_contact_chatter():
    env = _tap_env([0.005, 0.05, 0.20, 0.08])              # chatter, two taps, a swing (at 3.5 Hz a tap is < 0.114 s)
    assert r_tap(env, 3.5, 0.4) * env.step_dt == 3.0
    assert r_tap(env, 3.5, 0.4, min_air=0.02) * env.step_dt == 2.0


def _kick_env(cmd):
    n = cmd.shape[0]
    written = {}
    asset = SimpleNamespace(data=SimpleNamespace(root_link_vel_w=torch.zeros(n, 6)),
                            write_root_link_velocity_to_sim=lambda vel, env_ids: written.update(ids=env_ids.tolist()))
    env = SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=0,
                          episode_length_buf=torch.ones(n), command_manager=SimpleNamespace(get_command=lambda name: cmd))
    kick = PushKick.__new__(PushKick)
    kick._asset, kick._tiers, kick._grace, kick._block, kick._starts = asset, ((0.1, 0.2, 2.0, 5.0),), 2.0, 24, (0,)
    kick.time_left = torch.zeros(1, n)
    kick.t_since, kick.last_mag = torch.zeros(n), torch.zeros(n)
    kick.pushed = torch.zeros(n, dtype=torch.bool)
    kick._acc, kick._acc_block, kick.stats = kick._zero_acc(), None, {}
    return kick, env, written


def test_kicks_skip_robots_told_to_stand_and_redraw_their_timer():
    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
    kick, env, written = _kick_env(cmd)
    kick(env, None, kick._tiers, None, min_cmd=0.1)
    assert written["ids"] == [1]
    assert kick.time_left[0, 0] >= 2.0 and not bool(kick.pushed[0])
    kick, env, written = _kick_env(cmd)
    kick(env, None, kick._tiers, None)
    assert written["ids"] == [0, 1]


def test_the_rear_knees_take_their_own_correction_scale():
    from mp4_rl.skills.walker.schedule import residual_k
    k = residual_k(0.35, 0.35, residual_scale_knee_rear=0.1)
    assert [round(float(x), 2) for x in k] == [0.35] * 8 + [0.1, 0.35, 0.35, 0.1]
    assert bool((residual_k(0.35, 0.2) == residual_k(0.35, 0.2, residual_scale_knee_rear=None)).all())
