"""The physics-rate gait meter (mp4_rl/skills/walker/eval/run_metrics.py) on synthetic contact sequences: each gait
is labelled as what it is, a broken one is not, and the numbers come out as constructed."""
import numpy as np
import pytest

from mp4_rl.skills.walker.eval import run_metrics as rm

DT = rm.PHYS_DT
LEGS = ("FR", "FL", "RR", "RL")


def gait(offsets: dict, duty: float = 0.4, period: float = 0.25, seconds: float = 4.0) -> np.ndarray:
    """(T, 4) contacts: each leg down for ``duty`` of the cycle, starting at its phase offset."""
    t = np.arange(int(seconds / DT)) * DT
    return np.stack([((t / period - offsets[k]) % 1.0) < duty for k in LEGS], -1)


GAITS = {
    "trot": ({"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}, 0.5),
    "pace": ({"FL": 0.0, "RL": 0.0, "FR": 0.5, "RR": 0.5}, 0.5),
    "pronk": ({"FL": 0.0, "FR": 0.0, "RL": 0.0, "RR": 0.0}, 0.4),
    "bound": ({"FL": 0.0, "FR": 0.0, "RL": 0.5, "RR": 0.5}, 0.35),
    "half-bound": ({"FL": 0.0, "FR": 0.15, "RL": 0.55, "RR": 0.55}, 0.35),
    "gallop": ({"FL": 0.0, "FR": 0.15, "RR": 0.55, "RL": 0.70}, 0.3),       # rotary
}


@pytest.mark.parametrize("name", list(GAITS))
def test_each_gait_is_labelled_as_what_it_is(name):
    offsets, duty = GAITS[name]
    assert rm.analyse(gait(offsets, duty))["label"] == name


def test_a_bound_with_long_flights_is_still_a_bound():
    r = rm.analyse(gait(GAITS["bound"][0], duty=0.25))
    assert r["label"] == "bound"
    assert r["flight"] == pytest.approx(0.5, abs=0.01)
    assert r["rear_lag"] == pytest.approx(0.5, abs=0.01)


def test_the_numbers_come_out_as_constructed():
    r = rm.analyse(gait(GAITS["bound"][0], duty=0.35, period=0.25))
    assert r["cadence_hz"] == pytest.approx(4.0, rel=0.01)
    assert r["duty"] == pytest.approx(0.35, abs=0.01)
    assert r["flight"] == pytest.approx(0.30, abs=0.01)          # 1 - 2 x 0.35: two flights per stride
    assert r["front_split"] < 0.01 and r["rear_split"] < 0.01


def test_a_dragging_leg_is_mixed_and_standing_is_stand():
    c = gait(GAITS["bound"][0], duty=0.35)
    c[:, LEGS.index("RL")] = True
    assert rm.analyse(c)["label"] == "mixed"
    assert rm.analyse(np.ones((4000, 4), dtype=bool))["label"] == "stand"


def test_a_scuff_shorter_than_twenty_ms_is_not_a_step():
    c = gait(GAITS["trot"][0], duty=0.5)
    clean = rm.analyse(c)
    leg = LEGS.index("FL")
    swing = np.flatnonzero(~c[:, leg])
    c[swing[50]:swing[50] + 15, leg] = True                     # a 15 ms touch mid-swing
    assert rm.analyse(c)["cadence_hz"] == pytest.approx(clean["cadence_hz"], rel=1e-6)


def test_pitch_locked_to_the_stride_reads_near_one_and_noise_near_zero():
    c = gait(GAITS["bound"][0], duty=0.35, period=0.25)
    t = np.arange(len(c)) * DT
    locked = rm.analyse(c, pitch=0.1 * np.sin(2 * np.pi * t / 0.25 + 0.3))
    noise = rm.analyse(c, pitch=np.random.default_rng(0).normal(0.0, 0.1, len(c)))
    assert locked["pitch_lock"] > 0.95 and noise["pitch_lock"] < 0.05
    assert locked["pitch_amp_deg"] == pytest.approx(np.degrees(0.1) * np.sin(np.radians(81)), rel=0.05)


def test_the_guard_stretch_is_the_longest_continuous_time_over_the_current():
    current = np.zeros((2000, 12))
    current[100:400, 3] = 1.6          # 0.3 s over 1500 mA
    current[600:1300, 3] = 0.8         # 0.7 s over 500 mA only
    s = rm.servo_stats(current, np.zeros((2000, 12)), np.zeros((2000, 12)), np.full(12, 10.0))
    assert s["longest_over_1500ma_s"][3] == pytest.approx(0.3)
    assert s["longest_over_500ma_s"][3] == pytest.approx(0.7)
    assert s["longest_over_1500ma_s"][0] == 0.0


def test_a_chattering_stance_is_one_stance():
    c = gait(GAITS["trot"][0], duty=0.5, period=0.4)
    clean = rm.analyse(c)
    rng = np.random.default_rng(1)
    for j in range(4):
        edges = np.flatnonzero(np.diff(np.r_[0, c[:, j].astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):                   # every stance: a 1-12 ms loss every 30 ms
            for t in range(a + 15, b - 15, 30):
                c[t:t + rng.integers(1, 13), j] = False
    r = rm.analyse(c)
    assert r["label"] == "trot" and r["cadence_hz"] == pytest.approx(clean["cadence_hz"], rel=0.02)


def test_flight_does_not_turn_a_gait_into_another():
    """With long flights every pair of feet is often in the same state; the labels use touchdown timing instead."""
    assert rm.analyse(gait(GAITS["trot"][0], duty=0.2))["label"] == "trot"          # 60 % flight
    assert rm.analyse(gait(GAITS["pronk"][0], duty=0.25))["label"] == "pronk"       # 75 % flight
    assert rm.analyse(gait(GAITS["bound"][0], duty=0.15))["label"] == "bound"       # 70 % flight


def test_disorganised_footfalls_are_mixed():
    t = np.arange(4000) * DT
    periods = (0.23, 0.29, 0.31, 0.37)                       # each leg its own rhythm
    c = np.stack([((t / p) % 1.0) < 0.4 for p in periods], -1)
    r = rm.analyse(c)
    assert r["label"] == "mixed" and r["regularity"] < rm.MIN_REGULARITY


def test_servo_lag_is_the_rms_of_target_less_position_in_degrees():
    target = np.zeros((1000, 12))
    target[:, 4] = np.radians(10.0)
    s = rm.servo_stats(np.zeros((1000, 12)), np.zeros((1000, 12)), np.zeros((1000, 12)), np.full(12, 10.0),
                       target=target, position=np.zeros((1000, 12)))
    assert s["lag_deg"][4] == pytest.approx(10.0) and s["lag_deg"][0] == 0.0


def test_a_scuff_in_the_swing_longer_than_the_debounce_is_still_not_a_step():
    c = gait(GAITS["bound"][0], duty=0.35, period=0.25)              # stance 87 ms
    clean = rm.analyse(c)
    for j in range(4):
        swing = np.flatnonzero(~c[:, j])
        for k in range(30, len(swing) - 100, 163):                    # 30 ms brushes mid-swing
            c[swing[k]:swing[k] + 30, j] = True
    r = rm.analyse(c)
    assert r["label"] == "bound" and r["cadence_hz"] == pytest.approx(clean["cadence_hz"], rel=0.02)


# --- look measures (rm.look): what the eye sees ---------------------------------------------------------------------

GATHERED = {"FL": 0.0, "FR": 0.0, "RL": 0.7, "RR": 0.7}      # the rear pair lands as the front pair's flight ends


def test_a_gathered_bound_is_a_bound_and_a_lag_past_the_band_is_not():
    r = rm.analyse(gait(GATHERED, duty=0.3))
    assert r["label"] == "bound"
    assert r["rear_lag"] == pytest.approx(0.7, abs=0.01)
    late = {"FL": 0.0, "FR": 0.0, "RL": 0.8, "RR": 0.8}
    assert rm.analyse(gait(late, duty=0.15))["label"] != "bound"


def test_one_gathered_flight_is_twice_as_long_as_two_half_stride_flights():
    one = rm.look(gait(GATHERED, duty=0.3, period=0.25))
    two = rm.look(gait(GAITS["bound"][0], duty=0.3, period=0.25))
    assert one["long_flight_ms"] == pytest.approx(100.0, abs=3.0)       # 0.3 to 0.7 of a 250 ms stride
    assert two["long_flight_ms"] == pytest.approx(50.0, abs=3.0)        # two flights of 0.2 of a stride
    stand = rm.look(np.ones((4000, 4), dtype=bool))
    assert stand["long_flight_ms"] == 0.0


def ballistic_height(c: np.ndarray, z0: float = 0.07, g: float = 9.81) -> np.ndarray:
    """The base's height: still in stance, thrown up so that it lands where it took off in each flight."""
    z = np.full(len(c), z0)
    a, b = rm._runs(~c.any(1))
    for s, e in zip(a, b):
        t = np.arange(e - s) * DT
        tf = (e - s) * DT
        z[s:e] = z0 + 0.5 * g * tf * t - 0.5 * g * t ** 2
    return z


def test_the_rise_in_a_flight_is_ballistic_and_a_flat_body_does_not_rise():
    c = gait(GATHERED, duty=0.3, period=0.25)
    r = rm.look(c, height=ballistic_height(c))
    assert r["flight_rise_mm"] == pytest.approx(1000 * 9.81 * 0.1 ** 2 / 8, abs=1.0)      # 12.3 mm
    flat = rm.look(c, height=np.full(len(c), 0.07))
    assert flat["flight_rise_mm"] == pytest.approx(0.0, abs=1e-6)


def sine_positions(T: int, amp: np.ndarray, period: float = 0.25) -> np.ndarray:
    t = np.arange(T) * DT
    return amp[None] * np.sin(2 * np.pi * t / period)[:, None]


def test_the_sweep_is_the_range_and_a_stuck_hip_reads_zero():
    c = gait(GATHERED, duty=0.3)
    amp = np.zeros(12)
    amp[[1, 4]], amp[[7, 10]] = 0.1, 0.5                    # front hips +-0.1 rad, rear +-0.5
    r = rm.look(c, position=sine_positions(len(c), amp))
    front, rear = r["hip_sweep_deg"]
    assert front == pytest.approx(np.degrees(2 * 0.1 * np.sin(0.45 * np.pi)), rel=0.02)
    assert rear == pytest.approx(np.degrees(2 * 0.5 * np.sin(0.45 * np.pi)), rel=0.02)
    assert r["lr_sweep_diff"] == pytest.approx(0.0, abs=0.02)
    amp[4] = 0.0                                             # FL hip stuck
    stuck = rm.look(c, position=sine_positions(len(c), amp))
    assert stuck["hip_sweep_leg_deg"][1] == pytest.approx(0.0, abs=1e-6)
    assert stuck["lr_sweep_diff"] == pytest.approx(2.0, abs=0.05)


def feet_sweeping(c: np.ndarray, reach: float = 0.03, lift: float = 0.02, ground: float = 0.005):
    """Foot sites that move from ``reach`` ahead of the hip to ``reach`` behind it in each stance, and back in the
    swing at ``lift`` above the ground; hips at the origin, heading +x."""
    T = len(c)
    foot = np.zeros((T, 4, 3))
    for j in range(4):
        a, b = rm._runs(c[:, j])
        for k, (s, e) in enumerate(zip(a, b)):
            foot[s:e, j, 0] = np.linspace(reach, -reach, e - s)
            foot[s:e, j, 2] = ground
            if k + 1 < len(a):
                n = a[k + 1] - e
                foot[e:a[k + 1], j, 0] = np.linspace(-reach, reach, n)
                foot[e:a[k + 1], j, 2] = ground + lift * np.sin(np.pi * np.arange(n) / max(n - 1, 1))
    return foot, np.zeros((T, 4, 3)), np.zeros(T)


def test_reach_and_lift_come_out_as_constructed_and_a_shuffle_reads_small():
    c = gait(GATHERED, duty=0.3)
    foot, hip, yaw = feet_sweeping(c, reach=0.03, lift=0.02)
    r = rm.look(c, foot=foot, hip=hip, yaw=yaw)
    for k in ("reach_fwd_mm", "reach_back_mm"):
        assert r[k][0] == pytest.approx(30.0, abs=1.0) and r[k][1] == pytest.approx(30.0, abs=1.0)
    assert r["foot_lift_mm"][0] == pytest.approx(20.0, abs=1.0)
    assert r["reach_fwd_leg_mm"] == pytest.approx([30.0] * 4, abs=1.0)
    foot, hip, yaw = feet_sweeping(c, reach=0.005, lift=0.002)
    small = rm.look(c, foot=foot, hip=hip, yaw=yaw)
    assert small["reach_fwd_mm"][0] < 6.0 and small["foot_lift_mm"][0] < 3.0
    turned = rm.look(c, foot=foot, hip=hip, yaw=np.full(len(c), np.pi))     # facing -x: the reach flips sign
    assert turned["reach_fwd_mm"][0] == pytest.approx(-small["reach_fwd_mm"][0], abs=0.1)


def test_a_limp_shows_as_a_left_right_duty_difference():
    even = rm.look(gait(GAITS["bound"][0], duty=0.35))
    assert even["lr_duty_diff"] == pytest.approx(0.0, abs=0.01)
    c = gait(GAITS["bound"][0], duty=0.35)
    c[:, LEGS.index("FR")] = gait(GAITS["bound"][0], duty=0.15)[:, LEGS.index("FR")]
    assert rm.look(c)["lr_duty_diff"] == pytest.approx(0.20, abs=0.02)


def feet_planted(c: np.ndarray, land: float, v: float = 0.4):
    """Hips moving at ``v`` m/s along +x; each foot lands ``land`` m ahead of its hip and stays put until it lifts."""
    T = len(c)
    hip = np.zeros((T, 4, 3))
    hip[..., 0] = (v * np.arange(T) * DT)[:, None]
    foot = hip.copy()
    for j in range(4):
        a, b = rm._runs(c[:, j])
        for s, e in zip(a, b):
            foot[s:e, j, 0] = hip[s, j, 0] + land
    return foot, hip, np.zeros(T)


def test_a_stance_that_passes_under_the_hip_reads_as_a_push_and_a_tap_ahead_does_not():
    c = gait(GAITS["bound"][0], duty=0.3, period=0.25)               # 75 ms stances: 30 mm of travel at 0.4 m/s
    r = rm.look(c, foot=(fh := feet_planted(c, 0.015))[0], hip=fh[1], yaw=fh[2])
    assert r["stance_ms_leg"] == pytest.approx([75.0] * 4, abs=2.0)
    assert r["push_share_leg"] == pytest.approx([1.0] * 4)
    assert r["slip_mm_leg"] == pytest.approx([0.0] * 4, abs=0.1)        # the foot stays put on the ground
    tap = rm.look(c, foot=(fh := feet_planted(c, 0.040))[0], hip=fh[1], yaw=fh[2])
    assert tap["push_share_leg"] == pytest.approx([0.0] * 4)
    assert tap["reach_back_leg_mm"] == pytest.approx([-11.0] * 4, abs=1.5)   # leaves about 11 mm ahead


def test_jitter_shows_as_power_above_the_stride():
    c = gait(GATHERED, duty=0.3)
    amp = np.zeros(12)
    amp[[1, 2, 4, 5, 7, 8, 10, 11]] = 0.3
    smooth = rm.look(c, position=sine_positions(len(c), amp))
    shaky = sine_positions(len(c), amp) + sine_positions(len(c), amp * 0.1, period=1 / 25.0)
    assert smooth["hf_share"] < 0.01
    # speed power goes as (amplitude x frequency)^2: (0.03 x 25)^2 / ((0.3 x 4)^2 + (0.03 x 25)^2) = 0.28
    assert rm.look(c, position=shaky)["hf_share"] == pytest.approx(0.28, abs=0.02)


def _synthetic_gallop(T=4000, hz=4.0, dt=0.001, td=(0.18, 0.0, 0.64, 0.84), duty=0.3, noise=0.0, seed=0):
    """Feet that stand ``duty`` of each stride from their touchdown phase, the leg 0.8 of 110 mm long in the stance and
    0.55 at mid-swing; every foot directly below its hip; one flight per stride after FR's lift-off (0.48-0.64)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) * dt
    c = np.zeros((T, 4), bool)
    foot, hip = np.zeros((T, 4, 3)), np.zeros((T, 4, 3))
    hip[..., 2] = 0.1
    for j, p0 in enumerate(td):
        ph = (t * hz - p0) % 1.0
        c[:, j] = ph < duty
        sw = np.clip((ph - duty) / (1 - duty), 0, 1)
        length = np.where(c[:, j], 0.8, 0.8 - 0.25 * np.sin(np.pi * sw)) * rm.LEG_M
        foot[:, j, 0] = 0.02 * np.cos(2 * np.pi * ph) + noise * rng.standard_normal(T)
        foot[:, j, 2] = 0.1 - np.sqrt(np.maximum(length ** 2 - foot[:, j, 0] ** 2, 0))
    return c, foot, hip, np.zeros(T)


def test_leg_shape_reads_a_known_tuck_flight_and_regular_strides():
    c, foot, hip, yaw = _synthetic_gallop()
    r = rm.leg_shape(c, ~c.any(1), foot, hip, yaw)
    assert np.allclose(r["tuck_leg"], 0.25, atol=0.02)
    assert np.allclose(r["leg_len_td_leg"], 0.8, atol=0.01)
    assert np.allclose(r["leg_len_swing_min_leg"], 0.55, atol=0.02)
    assert r["flights_per_stride"] == 1.0 and r["one_flight_share"] == 1.0
    assert r["gathered_share"] == 1.0                      # the flight follows FR's lift-off
    assert r["path_consistency"] > 0.99


def test_path_consistency_falls_when_strides_differ():
    c, foot, hip, yaw = _synthetic_gallop(noise=0.01)
    assert rm.leg_shape(c, ~c.any(1), foot, hip, yaw)["path_consistency"] < 0.9


def test_landings_read_each_legs_impact_in_body_weights_and_the_downward_speed():
    n, w = 1000, 4.0
    contact = np.zeros((n, 4), dtype=bool)
    fz = np.zeros((n, 4))
    vz = np.zeros(n)
    for t in (100, 350, 600):                       # three touchdowns of the front-right foot, 100 ms stances
        contact[t:t + 100, 0] = True
        fz[t:t + 100, 0] = -w                       # the sensor reports support as negative
        fz[t + 5, 0] = -3.0 * w                     # an impact of three body weights
        vz[t] = -0.5                                # falling at 0.5 m/s
    out = rm.landing(contact, fz, vz, np.full(n, -w), w)
    assert abs(out["landing_bw_leg"][0] - 3.0) < 1e-9 and np.isnan(out["landing_bw_leg"][1])
    assert abs(out["touchdown_vz"] - 0.5) < 1e-9 and abs(out["load_over_weight"] - 1.0) < 1e-9
