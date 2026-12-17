"""The gait schedule's fade to standing at low forward commands (``stand_fade``) and the stand pay."""
import pytest
import torch

from mp4_rl.skills.walker.schedule import (ScheduleOptions, schedule_pay_balanced, stand_gate, stand_pay)


def test_the_gate_is_the_stand_below_lo_the_gait_above_hi_and_smooth_between():
    v = torch.tensor([0.0, 0.05, 0.1, 0.175, 0.25, 0.4, -0.3])
    g = stand_gate(v, 0.1, 0.25)
    assert torch.allclose(g[[0, 1, 2]], torch.zeros(3)) and torch.allclose(g[[4, 5, 6]], torch.ones(3))
    assert abs(float(g[3]) - 0.5) < 1e-6
    x = torch.linspace(0, 0.3, 61)
    assert bool((stand_gate(x, 0.1, 0.25).diff() >= 0).all())


def _feet(down, moving=False):
    f2 = torch.tensor([[4.0 if d else 0.0 for d in down]])
    v2 = torch.full((1, 4), 0.25 if moving else 0.0)
    return f2, v2


def test_what_standing_and_galloping_earn_at_zero_and_running_commands():
    duty = 0.3
    # standing still: every foot down and still
    f2, v2 = _feet([1, 1, 1, 1])
    want_up = torch.zeros(1, 4)          # the gait asks every foot up (mid-flight)
    want_down = torch.ones(1, 4)
    stand_at_gait_flight = float(schedule_pay_balanced(want_up, f2, v2, 0.25, 0.5, duty))
    stand_at_gait_stance = float(schedule_pay_balanced(want_down, f2, v2, 0.25, 0.5, duty))
    stand_still = float(stand_pay(f2, v2, 0.25, 0.5))
    # all feet in the air
    f2a, v2a = _feet([0, 0, 0, 0], moving=True)
    air_at_stand = float(stand_pay(f2a, v2a, 0.25, 0.5))
    assert stand_still > 0.99 and air_at_stand < 0.01
    # at a zero command (gate 0) standing earns the most; at a running command (gate 1) the pay is the gait's, as
    # before the fade existed
    assert stand_at_gait_flight < 0.01 and stand_at_gait_stance > 1.0
    # the stand's own normalisation (1) is no higher than the gait's best mean over a stride (about 0.9): stopping
    # early at running commands earns nothing extra
    assert stand_still <= 1.0


def test_the_options_refuse_a_stand_pay_without_a_fade_and_a_bad_fade():
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", stand_weight=1.0)
    with pytest.raises(ValueError):
        ScheduleOptions(gait="gallop", stand_fade=(0.3, 0.1))
    o = ScheduleOptions(gait="gallop", stand_fade=[0.1, 0.25], stand_weight=2.0)
    assert o.stand_fade == (0.1, 0.25)


def test_the_graded_stand_pay_pays_stepping_less():
    from types import SimpleNamespace
    from mp4_rl.skills.walker.schedule import r_stand

    def env_with(qd, vb, down):
        force = torch.zeros(1, 4, 3)
        force[0, :, 2] = torch.tensor([4.0 if d else 0.0 for d in down])
        robot = SimpleNamespace(data=SimpleNamespace(joint_vel=torch.full((1, 12), qd),
                                                     root_link_lin_vel_b=torch.tensor([[vb, 0.0, 0.0]])))
        cmd = SimpleNamespace(get_command=lambda name: torch.zeros(1, 3))
        return SimpleNamespace(scene={"feet_contact": SimpleNamespace(data=SimpleNamespace(force=force)),
                                      "robot": robot}, command_manager=cmd)
    march = float(r_stand(env_with(4.0, 0.1, [1, 0, 1, 0]), (0.1, 0.25), 3.0, graded=True))
    slower = float(r_stand(env_with(2.0, 0.05, [1, 1, 1, 0]), (0.1, 0.25), 3.0, graded=True))
    still = float(r_stand(env_with(0.0, 0.0, [1, 1, 1, 1]), (0.1, 0.25), 3.0, graded=True))
    assert march < slower < still and still > 0.99
    # the product form gives a marching robot next to nothing either way
    assert float(r_stand(env_with(4.0, 0.1, [1, 0, 1, 0]), (0.1, 0.25), 0.5)) < 1e-3
