"""The gait schedule (mp4_rl/skills/walker/schedule.py): each foot's desired contact follows its gait's timing, and the
options refuse what the firmware's clock cannot run."""
import pytest
import torch

from mp4_rl.skills.walker import schedule as sc


def contacts(gait: str, phi: float, duty: float = 0.35) -> list:
    c = sc.desired_contact(torch.tensor([phi]), sc.GAITS[gait], duty, 0.02)[0]
    return [round(float(x)) for x in c]                  # FR, FL, RR, RL


def test_a_bound_puts_the_front_pair_down_then_the_rear_pair():
    assert contacts("bound", 0.15) == [1, 1, 0, 0]
    assert contacts("bound", 0.65) == [0, 0, 1, 1]
    assert contacts("bound", 0.42) == [0, 0, 0, 0]          # a flight between the pairs (duty 0.35)


def test_a_gallop_lands_each_pair_apart():
    assert contacts("gallop", 0.05) == [0, 1, 0, 0]          # FL first
    assert contacts("gallop", 0.25) == [1, 1, 0, 0]
    assert contacts("gallop", 0.55) == [0, 0, 1, 0]          # then RR, then RL
    assert contacts("gallop", 0.75) == [0, 0, 1, 1]


def test_the_smoothed_contact_stays_in_zero_one_and_wraps():
    phi = torch.linspace(0, 1, 101)
    c = sc.desired_contact(phi, sc.GAITS["bound"], 0.35, 0.07)
    assert c.min() >= 0 and c.max() <= 1
    assert torch.allclose(c[0], c[-1], atol=1e-5)


def test_the_options_refuse_what_the_firmware_clock_cannot_run():
    with pytest.raises(ValueError):
        sc.ScheduleOptions(clock_hz=12.0)
    with pytest.raises(ValueError):
        sc.ScheduleOptions(gait="canter")
    assert sc.ScheduleOptions(gait="gallop").offsets == sc.GAITS["gallop"]


def test_a_leg_held_still_in_the_air_earns_no_stance_pay():
    c = torch.tensor([[1.0, 1.0, 0.0, 0.0]])                  # front pair due on the ground, rear pair in the air
    on_ground = sc.schedule_pay(c, torch.tensor([[4.0, 4.0, 0.0, 0.0]]), torch.zeros(1, 4), 0.25, 0.1)
    held_up = sc.schedule_pay(c, torch.tensor([[0.0, 4.0, 0.0, 0.0]]), torch.zeros(1, 4), 0.25, 0.1)
    assert float(on_ground) == pytest.approx(1.0, abs=1e-3)
    assert float(held_up) == pytest.approx(0.75, abs=1e-3)   # the held front foot earns nothing


# --- custom timing, rise, reach, the reference's decay ---------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402


def test_custom_touchdowns_give_one_gathered_flight_and_bad_ones_are_refused():
    opt = sc.ScheduleOptions(gait="bound", duty=0.3, touchdowns=(0.0, 0.0, 0.7, 0.7))
    c = lambda phi: [round(float(x)) for x in sc.desired_contact(torch.tensor([phi]), opt.offsets, 0.3, 0.02)[0]]  # noqa: E731
    assert c(0.15) == [1, 1, 0, 0] and c(0.85) == [0, 0, 1, 1]
    assert c(0.5) == [0, 0, 0, 0]                            # the one flight, 0.3-0.7
    assert c(0.99) == [0, 0, 1, 1] and c(0.01) == [1, 1, 0, 0]   # the rear lifts off as the front lands: no flight
    with pytest.raises(ValueError):
        sc.ScheduleOptions(touchdowns=(0.0, 0.0, 0.7))
    with pytest.raises(ValueError):
        sc.ScheduleOptions(touchdowns=(0.0, 0.0, 1.2, 0.7))


class FakeEnv:
    """The few fields the schedule's terms read: feet contacts, the base's height, the clock."""

    def __init__(self, n: int = 1, clock_hz: float = 4.0):
        self.num_envs, self.step_dt, self.common_step_counter = n, 0.02, 0
        self.episode_length_buf = torch.full((n,), 5)
        self.clock_phi0 = torch.zeros(n)
        self.extras = {}
        self.found = torch.ones(n, 4)
        self.z = torch.full((n,), 0.07)
        self.scene = {"feet_contact": SimpleNamespace(data=SimpleNamespace(found=None)),
                      "robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=None))}

    def set(self, phi: float, down, z: float):
        self.episode_length_buf = torch.full((self.num_envs,), int(round(phi / 4.0 / self.step_dt)) + 100)
        self.clock_phi0 = torch.full((self.num_envs,), phi) - (4.0 * self.episode_length_buf.float() * self.step_dt) % 1.0
        self.scene["feet_contact"].data.found = torch.tensor([down], dtype=torch.float32)
        self.scene["robot"].data.root_link_pos_w = torch.tensor([[0.0, 0.0, z]])


def test_the_rise_pays_height_above_take_off_only_in_a_real_scheduled_flight():
    off, kw = (0.0, 0.0, 0.7, 0.7), dict(duty=0.3, sigma=0.02, clock_hz=4.0, cap=0.03)
    env = FakeEnv()
    env.set(0.25, [1, 1, 0, 0], 0.070)
    assert float(sc.r_rise(env, off, **kw)) == 0.0          # the front pair down: no flight
    env.set(0.31, [0, 0, 0, 0], 0.072)                      # take-off at 72 mm
    assert float(sc.r_rise(env, off, **kw)) == pytest.approx(0.0, abs=1e-6)
    env.set(0.50, [0, 0, 0, 0], 0.087)                      # 15 mm above take-off: half the cap
    assert float(sc.r_rise(env, off, **kw)) == pytest.approx(0.5, abs=1e-4)
    env.set(0.50, [0, 0, 0, 0], 0.200)
    assert float(sc.r_rise(env, off, **kw)) == pytest.approx(1.0)       # capped
    env.set(0.55, [1, 0, 0, 0], 0.090)                      # tall but a foot down: nothing
    assert float(sc.r_rise(env, off, **kw)) == 0.0


def test_the_reach_pays_the_stance_travel_once_and_a_still_leg_nothing(monkeypatch):
    env = FakeEnv()
    ahead = {"d": torch.zeros(1, 4)}
    monkeypatch.setattr(sc, "foot_ahead_of_hip", lambda e: ahead["d"])
    env.set(0.0, [0, 0, 0, 0], 0.07)
    sc.r_reach(env, 0.03, 4.0)
    ahead["d"] = torch.tensor([[0.03, 0.03, 0.0, 0.0]])
    env.set(0.0, [1, 1, 0, 0], 0.07)                        # the front feet land 30 mm ahead of their hips
    assert float(sc.r_reach(env, 0.03, 4.0)) == 0.0         # nothing paid at touchdown
    ahead["d"] = torch.tensor([[-0.03, 0.03, 0.0, 0.0]])    # FR swept 60 mm back under its hip; FL did not move
    env.set(0.3, [0, 0, 0, 0], 0.07)
    left = float(sc.r_reach(env, 0.03, 4.0)) * env.step_dt
    assert left == pytest.approx(1.0 / (4 * 4.0), abs=1e-6)            # FR's full sweep, FL nothing
    assert float(sc.r_reach(env, 0.03, 4.0)) == 0.0         # still in the air: paid once


def test_the_reference_decays_to_its_floor_and_never_to_zero():
    env = FakeEnv()
    assert sc.reference_scale(env, 0, 0.25, 24) == 1.0
    env.common_step_counter = 24 * 500
    assert sc.reference_scale(env, 1000, 0.25, 24) == pytest.approx(0.625)
    env.common_step_counter = 24 * 5000
    assert sc.reference_scale(env, 1000, 0.25, 24) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        sc.ScheduleOptions(reference_floor=0.0)


def test_a_hip_held_still_beside_a_moving_one_is_charged(monkeypatch):
    from mp4_rl.common import mdp
    q = {"v": torch.zeros(1, 12)}
    monkeypatch.setattr(mdp, "servo_action", lambda e: SimpleNamespace(true_rel=lambda: q["v"]))
    def run(moving_legs):
        env = FakeEnv()
        out = 0.0
        for k in range(200):
            env.episode_length_buf = torch.full((1,), k + 2)
            v = torch.zeros(1, 12)
            for leg in moving_legs:
                v[0, 3 * leg + 1] = 0.5 * float(torch.sin(torch.tensor(2 * 3.14159 * 4 * k * 0.02)))
            q["v"] = v
            out = float(sc.r_sweep_balance(env, 1.0))
        return out
    assert run([0, 1, 2, 3]) == pytest.approx(0.0, abs=1e-6)      # all four hips alike
    assert run([1, 2, 3]) > 1.0                                    # the front right held still


# --- the push: a stance sweeping through the hip, followed at the physics rate -----------------------------------------

class PushEnv:
    """The fields a ``PushTracker`` reads, for one robot commanded at ``v`` m/s."""

    def __init__(self, v: float = 0.4):
        self.num_envs, self.device, self.step_dt, self.physics_dt = 1, "cpu", 0.02, 0.001
        self.episode_length_buf = torch.tensor([5])
        self.metrics_manager = SimpleNamespace(compute_substep=lambda: None)
        self.command_manager = SimpleNamespace(get_command=lambda name: torch.tensor([[v, 0.0, 0.0]]))


def stance(tracker, ahead, gap_at=None, foot=0, up=25):
    """One foot down for ``len(ahead)`` physics steps at those distances ahead of its hip (a gap of 15 steps from
    ``gap_at``), then ``up`` steps in the air; returns what that foot earned."""
    for k, x in enumerate(ahead):
        down = torch.zeros(1, 4, dtype=torch.bool)
        down[0, foot] = gap_at is None or not (gap_at <= k < gap_at + 15)
        d = torch.zeros(1, 4)
        d[0, foot] = x
        tracker.step(down, d)
    for _ in range(up):
        tracker.step(torch.zeros(1, 4, dtype=torch.bool), torch.zeros(1, 4))
    return tracker.take()[0, foot].item()


def test_the_push_pays_a_stance_that_sweeps_through_the_hip_and_nothing_else():
    # duty 0.4 at 4 Hz: a 100 ms stance; at 0.4 m/s it travels 40 mm, so full pay asks 20 mm ahead and 20 mm behind
    tr = sc.PushTracker(PushEnv(0.4), duty=0.4, clock_hz=4.0)
    assert stance(tr, torch.linspace(0.02, -0.02, 100)) == pytest.approx(1.0)
    assert stance(tr, torch.linspace(0.05, 0.02, 100)) == 0.0                 # a tap ahead of the hip
    assert stance(tr, torch.linspace(-0.01, -0.03, 100)) == 0.0               # planted behind the hip
    assert stance(tr, torch.full((100,), 0.0)) == 0.0                         # held under the hip
    assert stance(tr, torch.linspace(0.01, -0.01, 100)) == pytest.approx(0.25)   # half as far each way
    assert stance(tr, torch.linspace(0.02, -0.02, 50)) == pytest.approx(0.5)     # half the scheduled stance
    assert stance(tr, torch.linspace(0.02, -0.02, 100), foot=3) == pytest.approx(1.0)


def test_quick_taps_earn_no_more_than_one_stance():
    tr = sc.PushTracker(PushEnv(0.4), duty=0.4, clock_hz=4.0)
    one = stance(tr, torch.linspace(0.02, -0.02, 100))
    taps = sum(stance(tr, torch.linspace(0.02, -0.02, 25)) for _ in range(4))     # four 25 ms taps
    assert taps <= one + 1e-6


def test_a_short_gap_does_not_end_a_stance_and_short_or_reset_stances_earn_nothing():
    env = PushEnv(0.4)
    tr = sc.PushTracker(env, duty=0.4, clock_hz=4.0)
    assert stance(tr, torch.linspace(0.02, -0.02, 100), gap_at=50) == pytest.approx(1.0)   # a 15 ms gap: one stance
    assert stance(tr, torch.linspace(0.02, -0.02, 15)) == 0.0                                # under 20 ms
    env.episode_length_buf = torch.tensor([0])                       # the stance begins in an episode's first step
    for x in torch.linspace(0.02, 0.0, 20):
        tr.step(torch.tensor([[True, False, False, False]]), torch.tensor([[float(x), 0.0, 0.0, 0.0]]))
    env.episode_length_buf = torch.tensor([3])
    assert stance(tr, torch.linspace(0.0, -0.02, 80)) == 0.0


def test_the_push_reward_installs_its_tracker_on_the_physics_step_hook():
    env = PushEnv(0.4)
    calls = []
    env.metrics_manager.compute_substep = lambda: calls.append(1)
    env.scene = {"feet_contact": SimpleNamespace(data=SimpleNamespace(found=torch.ones(1, 4)))}
    assert float(sc.r_push(env, 0.4, 4.0)) == 0.0
    env.push_tracker.step = lambda: calls.append(2)
    env.metrics_manager.compute_substep()
    assert calls == [1, 2]                                           # the original hook still runs, then the tracker


def test_a_graded_push_pays_a_near_miss_something_and_keeps_the_full_sweep_at_one():
    half, stood = torch.tensor([[0.02]]), torch.ones(1, 4)
    td, lift = torch.full((1, 4), 0.02), torch.full((1, 4), 0.01)          # lands 20 ahead, leaves 10 ahead
    assert float(sc.push_pay(td, lift, half, stood)[0, 0]) == 0.0           # strict: nothing
    near = float(sc.push_pay(td, lift, half, stood, graded=0.06)[0, 0])
    assert near == pytest.approx((0.06 - 0.01) / 0.08)                      # graded: 0.625
    assert float(sc.push_pay(td, -td, half, stood, graded=0.06)[0, 0]) == pytest.approx(1.0)
    worse = float(sc.push_pay(td, torch.full((1, 4), 0.03), half, stood, graded=0.06)[0, 0])
    assert worse < near                                                     # leaving further ahead earns less
