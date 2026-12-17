import math

import pytest
import torch

from mp4_rl.skills.walker.schedule import (ScheduleOptions, StrideNet, desired_contact, quat_yaw_pitch,
                                           schedule_pay_balanced)

GALLOP = (0.18, 0.0, 0.64, 0.84)


def _stride_mean(down: torch.Tensor, duty: float = 0.3) -> float:
    phi = torch.linspace(0, 1, 2001)[:-1]
    c = desired_contact(phi, GALLOP, duty, 0.04)
    f2 = torch.where(down(phi, c), 1.0, 0.0)
    return float(schedule_pay_balanced(c, f2, torch.zeros_like(c), 0.25, 0.1, duty).mean())


def test_the_balanced_footfall_pay_gives_standing_and_flying_half_and_the_gallop_most():
    stand = _stride_mean(lambda phi, c: torch.ones_like(c, dtype=torch.bool))
    air = _stride_mean(lambda phi, c: torch.zeros_like(c, dtype=torch.bool))
    gallop = _stride_mean(lambda phi, c: c > 0.5)
    assert stand == pytest.approx(0.5, abs=0.01) and air == pytest.approx(0.5, abs=0.01)
    assert gallop > 0.9


def test_a_pitch_about_the_body_y_reads_back_as_the_references_pitch():
    yaw, pitch = torch.tensor([0.0, 1.3, -2.5]), torch.tensor([0.2, -0.15, 0.1])
    w, x, y, z = quat_yaw_pitch(yaw, pitch).unbind(-1)
    # gravity (0, 0, -1) in the body frame: the third row of the rotation matrix, negated
    gx = -(2 * (x * z - w * y))
    gz = -(1 - 2 * (x * x + y * y))
    assert torch.allclose(torch.atan2(gx, -gz), pitch, atol=1e-6)


def test_the_stride_network_saves_and_loads_and_reads_the_phase_as_a_circle(tmp_path):
    net = StrideNet((8, 8, 8))
    net.save(tmp_path / "s.pt", joints="all")
    back = StrideNet.load(tmp_path / "s.pt")
    phi, vx = torch.tensor([0.0, 0.25, 0.999999]), torch.tensor([0.3, 0.4, 0.3])
    assert torch.allclose(net(phi, vx), back(phi, vx))
    assert torch.allclose(back(phi[:1], vx[:1]), back(phi[2:], vx[2:]), atol=1e-4)


def test_starting_on_the_stride_needs_a_reference():
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", start_on_stride=0.9)
    assert ScheduleOptions(gait="gallop", start_on_stride=0.9, reference="r.npz").start_on_stride == 0.9


def test_a_robot_started_mid_stride_is_not_charged_for_the_one_foot_it_lands_on():
    from types import SimpleNamespace

    from mp4_rl.skills.walker.schedule import r_load_balance
    force = torch.zeros(2, 4, 3)
    force[:, 1, 2] = 4.0                                   # the front-left foot alone carries the robot
    sensor = SimpleNamespace(data=SimpleNamespace(force=force))
    env = SimpleNamespace(scene={"feet_contact": sensor}, step_dt=0.02, episode_length_buf=torch.tensor([0, 1]))
    assert torch.allclose(r_load_balance(env, tau=1.0), torch.zeros(2))


def test_the_reference_lag_and_the_correction_cap_refuse_what_makes_no_sense():
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", ref_lag=1.0)
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", residual_scale=0.0)
    o = ScheduleOptions(gait="gallop", ref_lag=0.16, residual_scale=0.35)
    assert (o.ref_lag, o.residual_scale) == (0.16, 0.35)


def test_the_abduction_correction_scale_is_its_own():
    from mp4_rl.skills.walker.schedule import residual_k
    k = residual_k(0.35, 0.5)
    assert torch.allclose(k[[0, 3, 6, 9]], torch.full((4,), 0.5))
    assert torch.allclose(k[[1, 2, 4, 5, 7, 8, 10, 11]], torch.full((8,), 0.35))
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", residual_scale_abd=0.0)


def test_the_schedule_lag_is_a_share_of_the_stride():
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", schedule_lag=1.0)
    assert ScheduleOptions(gait="gallop", schedule_lag=0.22).schedule_lag == 0.22
    phi = torch.tensor([0.30])
    off = (0.18, 0.0, 0.64, 0.84)
    # with the lag the schedule at phase phi is the unlagged one at phi - lag
    assert torch.allclose(desired_contact((phi - 0.22) % 1.0, off, 0.3, 0.04), desired_contact(torch.tensor([0.08]), off, 0.3, 0.04))


def test_the_touchdown_pay_pays_a_landing_on_time_and_ignores_a_quick_tap():
    from types import SimpleNamespace
    from mp4_rl.skills.walker.schedule import r_touchdown
    n = 3
    contact_time = torch.zeros(n, 4)
    contact_time[:, 2] = 0.005                                    # the rear-right landed 5 ms ago in each robot
    last_air = torch.zeros(n, 4)
    last_air[:, 2] = torch.tensor([0.15, 0.15, 0.03])             # the third robot's landing ends a 30 ms tap
    data = SimpleNamespace(current_contact_time=contact_time, last_air_time=last_air)
    sensor = SimpleNamespace(data=data, compute_first_contact=lambda dt: (contact_time > 0) & (contact_time < dt))
    # clock: phase 0.86 + 5 ms x 4 Hz in robot 0 (on time for 0.64 + 0.22), 0.36 in robot 1 (half a stride off)
    env = SimpleNamespace(scene={"feet_contact": sensor}, step_dt=0.02, episode_length_buf=torch.zeros(n),
                          clock_phi0=torch.tensor([0.88, 0.38, 0.88]))
    pay = r_touchdown(env, (0.18, 0.0, 0.64, 0.84), 4.0, 0.06, 0.22, 0.1)
    assert float(pay[0]) > 0.95 and float(pay[1]) < 1e-3 and float(pay[2]) == 0.0
