#!/usr/bin/env python3
"""Running-gait metrics at the physics rate: flight, cadence, duty factor, the footfall pattern, body pitch and the
servos' load, from contacts and servo states sampled every 1 ms physics step.

    python -m mp4_rl.skills.walker.eval.run_metrics --policy mp4_rl/skills/walker/policies/sku1_sprint \\
        --speeds 0.2 0.35 0.5 0.7 --heading-loop --device cpu --json runs/eval_run/sprint.json

``gait_metrics`` measures the same feet once per 20 ms policy step. That is too coarse for a run: a flight lasts tens
of milliseconds. Here a ``Recorder`` hooks the env's per-substep step (``metrics_manager.compute_substep``, called
after every physics step), so nothing in the simulation changes.

Definitions (per robot, over its window after the settle; legs FR, FL, RR, RL):

- contacts: the ``feet_contact`` sensor's ``found`` at every physics step, debounced (``debounce``): gaps shorter than
  ``MIN_EVENT_S`` (20 ms) are filled first, then contacts shorter than it are dropped. A stance foot chatters (the
  walker's lose contact for 1-12 ms several times a stance), so a flight shorter than 20 ms is not counted. Then
  scuffs are dropped (``drop_scuffs``): a contact shorter than ``SCUFF_SHARE`` (0.4) of the leg's long stances (90th
  percentile) is a foot brushing the floor in its swing, not a step.
- ``flight``: the share of the window with all four feet off the ground (a scuff counts as ground). ``cadence_hz``: strides per second, 1 / the
  mean time between a leg's touchdowns, averaged over legs. ``duty``: each leg's share of its whole cycles in contact.
- phases: each leg's touchdowns placed in FL's cycles (``gait_metrics.relative_phases``), circular mean. ``front_split``
  and ``rear_split``: how far apart the two feet of the front and of the rear pair land, as a share of the stride (0:
  together). ``rear_order``: the rear-left foot's touchdown after the rear-right's, ``front_order``: the front-right's
  after the front-left's, signed shares of a stride (a gallop led by FL and RR: both positive). ``rear_lag``: the rear
  pair's mean touchdown phase after the front pair's (a bound: about 0.5).
  ``diag_split`` and ``lateral_split``: the same for the diagonal pairs (FL-RR, FR-RL) and the lateral pairs (FL-RL,
  FR-RR), the larger of the two. ``regularity``: the smallest, over legs, of the concentration of its touchdown phases
  in FL's cycles (1: every stride the same; a disorganised gait falls well below).
- ``sync``: for a pair of feet, the share of time both are in the same state (reported only: flight puts every pair in
  the same state, so it is not used to label).
- ``label``, from touchdown timing only (first match): ``stand`` (no leg with three touchdowns); ``mixed`` (some legs
  stepping, not all, or ``regularity`` under 0.7); then, with "together" a split under ``TOGETHER`` (0.12 of a stride)
  and "in turn" the rear lag 0.25-0.75 (``IN_TURN``: a gathered bound lands its rear pair about 0.7 of a stride after
  the front): ``pronk`` (both pairs together, the rear lag within 0.12 of 0); ``bound`` (both
  pairs together, in turn); ``half-bound`` (one pair together, the other split up to 0.30, in turn); ``gallop`` (both
  pairs split 0.12-0.30, in turn); ``trot`` (both diagonals split under ``TROT_DIAG``, 0.22: the walker's diagonal
  feet land up to 0.21 apart and a four-beat walk's 0.25; the front pair split over 0.35); ``pace`` (both
  lateral pairs together, the front pair split over 0.35); otherwise ``mixed``.
- ``pitch_amp_deg``: half the 5th-95th percentile range of body pitch. ``pitch_lock``: the share of the pitch's
  variance that a sine at the stride's phase explains (1: pitch follows the stride exactly). ``bounce_mm``: the 5th-95th
  percentile range of the base's height.
- look (``look``; what the eye sees, which the flight share does not): ``long_flight_ms``, each stride's longest
  flight (median); ``flight_rise_mm``, the base's peak in a flight above its height at take-off (ballistic:
  g t^2 / 8), median and 90th percentile (``flight_rise_p90_mm``); ``push_rise_mm``, the same peak above the base's
  mean over the 60 ms before the flight (it also counts the push out of a crouch); ``hip_sweep_deg`` and
  ``knee_sweep_deg``, the 5th-95th percentile range of the servo positions, front and rear pairs (and per leg);
  ``reach_fwd_mm`` and ``reach_back_mm``, how far a foot is ahead of its hip at touchdown and behind it at lift-off,
  along the body's heading, front and rear (and per leg: a pair's mean hides one folded leg beside a stretched one);
  ``foot_lift_mm``, a foot's highest point in its swing above its height
  in stance; ``lr_sweep_diff`` and ``lr_duty_diff``, the larger left/right difference within a pair (sweep as a share
  of the pair's mean; duty as a share of the stride). Per leg: ``stance_ms_leg``, a stance's length (median);
  ``push_share_leg``, the share of stances that end behind the hip; ``slip_mm_leg``, how far the foot moves over the
  ground between touchdown and lift-off (median). ``hf_share``: the share of the hips' and knees' speed spectrum above
  ``HF_HZ`` (jitter rather than stride). ``nonfoot_load``: the share of the robot's vertical load carried by anything
  but its feet (thighs or shins on the ground), from a contact sensor on every body (``BODY_LOAD``).
- leg shape (``leg_shape``), per leg, the hip-to-foot distance as a share of the 110 mm leg: at touchdown
  (``leg_len_td_leg``), at lift-off (``leg_len_lo_leg``), its least in the stance and in the swing; ``tuck_leg``, how
  much a leg shortens from lift-off to its least in the swing, front and rear in ``tuck``; ``lift_share_leg``, the
  swing's foot lift as a share of the leg. ``path_consistency_leg``: each stride's foot path about its hip (fore-aft
  and height, 50 phases from one front-left touchdown to the next, less its mean) correlated with the leg's mean
  stride (1: every stride the same shape), averaged over legs in ``path_consistency``. ``flights_per_stride``
  (median) and ``one_flight_share`` (strides with exactly one flight); ``gathered_share``: the flights that follow a
  front foot's lift-off (a running dog's first flight) rather than a rear one's. ``body_height_mm``: the base's median
  height above the floor (how high the body rides).
- servos: each servo's peak speed (rad/s) and motor current (A, the servo model's), the share of steps at full duty
  (``SAT_DUTY``), the longest continuous stretch above each of ``GUARDS_MA`` (s), the mean I^2 R heat (W, the
  model's winding resistance), and ``lag_deg``: the rms of the servo's target (after the command delay) less its
  position, in degrees (how far the servo falls behind what it is asked).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mp4_rl.skills.walker.eval.gait_metrics import LEGS, circ_mean, relative_phases, touchdowns, wrap_half

PHYS_DT = 0.001
MIN_EVENT_S = 0.020
MIN_TOUCHDOWNS = 3
SAT_DUTY = 0.985
GUARDS_MA = (500.0, 1500.0)       # the firmware's default walking guard, and the one the exported files set
FR, FL, RR, RL = (LEGS.index(k) for k in ("FR", "FL", "RR", "RL"))
TOGETHER = 0.12                   # two feet land "together": within this share of a stride
SPLIT_MAX = 0.30                  # a gallop's pair: split up to this
MIN_REGULARITY = 0.7
SCUFF_SHARE = 0.4
IN_TURN = (0.25, 0.75)            # a bound's rear lag: half a stride, or a gathered bound's 0.65-0.75
TROT_DIAG = 0.22                  # a trot's diagonal feet: the shipped walker's land 0.01-0.21 apart; a walk's 0.25
SETTLE_S = 2.0
DT = 0.02


def debounce(c, dt: float = PHYS_DT, min_s: float = MIN_EVENT_S) -> np.ndarray:
    """(T,) or (T, k) contact: gaps shorter than ``min_s`` filled, then contacts shorter than ``min_s`` removed."""
    c = np.asarray(c, dtype=bool)
    if c.ndim == 2:
        return np.stack([debounce(c[:, j], dt, min_s) for j in range(c.shape[1])], -1)
    n = int(round(min_s / dt))
    c = c.copy()
    for value in (False, True):
        edges = np.flatnonzero(np.diff(np.r_[0, (c == value).astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < n and a > 0 and b < len(c):           # an inner run, too short: flip it
                c[a:b] = not value
    return c


def _runs(x) -> tuple[np.ndarray, np.ndarray]:
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(x, dtype=np.int8), 0]))
    return edges[::2], edges[1::2]


def drop_scuffs(c, share: float = SCUFF_SHARE) -> np.ndarray:
    """(T, k) contact: per leg, contacts shorter than ``share`` of its long contacts (the 90th percentile; a scuff in
    every swing would pull a median down) removed."""
    c = np.asarray(c, dtype=bool).copy()
    for j in range(c.shape[1]):
        a, b = _runs(c[:, j])
        if len(a) < 3:
            continue
        short = (b - a) < share * np.percentile(b - a, 90)
        for s0, s1 in zip(a[short], b[short]):
            c[s0:s1, j] = False
    return c


def longest_run(x) -> int:
    """The longest run of True in (T,) ``x``, in samples."""
    x = np.asarray(x, dtype=bool)
    if not x.any():
        return 0
    edges = np.flatnonzero(np.diff(np.r_[0, x.astype(np.int8), 0]))
    return int((edges[1::2] - edges[::2]).max())


def _pair_phase(ph_a: float, ph_b: float) -> float:
    return circ_mean([ph_a, ph_b])


def _concentration(ph) -> float:
    """The resultant length of phases in [0, 1) (1: all equal; 0: spread evenly)."""
    ph = np.asarray(ph, dtype=float)
    return float(np.abs(np.exp(2j * np.pi * ph).mean())) if ph.size else 0.0


def _split(td_a, td_b) -> float:
    """How far apart two legs land, as a share of A's stride (0 together, 0.5 in antiphase)."""
    return abs(wrap_half(circ_mean(relative_phases(td_a, td_b))))


def analyse(contact, dt: float = PHYS_DT, pitch=None, height=None) -> dict:
    """One robot's gait over its window. ``contact`` (T, 4) bool (FR, FL, RR, RL); ``pitch`` (T,) rad; ``height``
    (T,) m."""
    raw = debounce(contact, dt)
    c = drop_scuffs(raw)                    # steps: the timing; ``raw``: any touch of the floor (flight)
    T = len(c)
    off = ~raw.any(1)
    r = {"flight": float(off.mean()), "seconds": T * dt}
    same4 = float((c.all(1) | off).mean())
    sync = lambda a, b: float((c[:, a] == c[:, b]).mean())          # noqa: E731
    r["sync"] = {"front": sync(FL, FR), "rear": sync(RL, RR), "diag_FL_RR": sync(FL, RR), "diag_FR_RL": sync(FR, RL),
                 "left": sync(FL, RL), "right": sync(FR, RR), "all_four": same4}
    td = [touchdowns(c[:, j]) for j in range(4)]
    stepping = [len(t) >= MIN_TOUCHDOWNS for t in td]
    if not all(stepping):
        r["label"] = "mixed" if any(stepping) else "stand"
        r["touchdowns_per_leg"] = [len(t) for t in td]
        return r
    periods = [float(np.diff(t).mean() * dt) for t in td]
    duty = [float(c[t[0]:t[-1], j].mean()) for j, t in enumerate(td)]
    rel = [relative_phases(td[FL], td[j]) for j in range(4)]
    ph = [circ_mean(rel[j]) if j != FL else 0.0 for j in range(4)]
    regularity = min(_concentration(rel[j]) for j in range(4) if j != FL)
    front_split, rear_split = _split(td[FL], td[FR]), _split(td[RL], td[RR])
    diag_split = max(_split(td[FL], td[RR]), _split(td[FR], td[RL]))
    lateral_split = max(_split(td[FL], td[RL]), _split(td[FR], td[RR]))
    rear_lag = (_pair_phase(ph[RL], ph[RR]) - _pair_phase(ph[FL], ph[FR])) % 1.0
    # signed: how far after the right foot the left one lands in the rear pair, and the right after the left in front
    rear_order = float(wrap_half(circ_mean(relative_phases(td[RR], td[RL]))))
    front_order = float(wrap_half(circ_mean(relative_phases(td[FL], td[FR]))))
    period = float(np.mean(periods))
    r.update(cadence_hz=1.0 / period, period_s=period, duty=float(np.mean(duty)), duty_per_leg=duty,
             phase_vs_FL=dict(zip(LEGS, ph)), front_split=front_split, rear_split=rear_split, diag_split=diag_split,
             lateral_split=lateral_split, rear_lag=rear_lag, regularity=regularity, rear_order=rear_order,
             front_order=front_order)
    together = lambda x: x < TOGETHER                                 # noqa: E731
    split = lambda x: TOGETHER <= x <= SPLIT_MAX                      # noqa: E731
    in_turn = IN_TURN[0] <= rear_lag <= IN_TURN[1]
    if regularity < MIN_REGULARITY:
        label = "mixed"
    elif together(front_split) and together(rear_split) and abs(wrap_half(rear_lag)) < TOGETHER:
        label = "pronk"
    elif together(front_split) and together(rear_split) and in_turn:
        label = "bound"
    elif in_turn and ((together(front_split) and split(rear_split)) or (split(front_split) and together(rear_split))):
        label = "half-bound"
    elif in_turn and split(front_split) and split(rear_split):
        label = "gallop"
    elif diag_split < TROT_DIAG and front_split > 0.35:
        label = "trot"
    elif together(lateral_split) and front_split > 0.35:
        label = "pace"
    else:
        label = "mixed"
    r["label"] = label
    if pitch is not None:
        p = np.asarray(pitch, dtype=float)
        lo, hi = np.percentile(p, [5, 95])
        r["pitch_amp_deg"] = float(np.degrees(hi - lo) / 2)
        r["pitch_lock"] = _phase_lock(p, td[FL], T)
    if height is not None:
        lo, hi = np.percentile(np.asarray(height, dtype=float), [5, 95])
        r["bounce_mm"] = float(1000.0 * (hi - lo))
    return r


def _phase_lock(x: np.ndarray, td: np.ndarray, T: int) -> float:
    """R^2 of ``x`` against a sine and cosine of the stride phase (from one leg's touchdowns), inside whole cycles."""
    a, b = int(td[0]), int(td[-1])
    phase = np.full(T, np.nan)
    for k in range(len(td) - 1):
        phase[td[k]:td[k + 1]] = (np.arange(td[k + 1] - td[k])) / (td[k + 1] - td[k])
    y, ph = x[a:b], phase[a:b]
    A = np.stack([np.ones_like(ph), np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)], -1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    var = float(np.var(y))
    return float(1.0 - np.var(y - A @ coef) / var) if var > 0 else 0.0


LOOK_KEYS = ("long_flight_ms", "flights_per_s", "flight_rise_mm", "flight_rise_p90_mm", "push_rise_mm", "hip_sweep_deg",
             "knee_sweep_deg", "reach_fwd_mm", "reach_back_mm", "foot_lift_mm", "lr_sweep_diff", "lr_duty_diff",
             "stance_ms_leg", "push_share_leg", "slip_mm_leg", "hf_share", "nonfoot_load", "leg_len_td_leg",
             "leg_len_lo_leg", "leg_len_stance_min_leg", "leg_len_swing_min_leg", "tuck_leg", "tuck", "lift_share_leg",
             "path_consistency_leg", "path_consistency", "flights_per_stride", "one_flight_share", "gathered_share",
             "body_height_mm", "landing_bw_leg", "landing_p90_bw_leg", "landing_bw", "touchdown_vz", "touchdown_vz_p90",
             "load_over_weight")
HF_HZ = 8.0
IMPACT_S = 0.040        # a touchdown's impact: the first 40 ms of its stance
BODY_LOAD = "body_load"


def add_body_load_sensor(cfg) -> None:
    """Add a contact sensor between every robot body and the terrain (``BODY_LOAD``, net force per body) to an env
    config, for ``nonfoot_load``."""
    from mjlab.sensor import ContactMatch, ContactSensorCfg
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name=BODY_LOAD, primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"), reduce="netforce",
        num_slots=1),)
PRE_S = 0.060                     # push_rise_mm: the base's mean over this long before a flight
LEG_M = 0.110                     # the SKU1's leg (thigh + shin), for the leg-shape shares
PATH_K = 50                       # leg_shape: phases per stride for the foot path's consistency


def leg_shape(c, flight, foot, hip, yaw, leg_m: float = LEG_M) -> dict:
    """How each leg extends and tucks, how alike its strides are, and where the flights sit (module docstring, "look").
    ``c`` (T, 4) bool contacts (FR, FL, RR, RL), ``flight`` (T,) bool all four feet up, ``foot`` and ``hip`` (T, 4, 3)
    in the world, m, ``yaw`` (T,) rad; strides run from one front-left touchdown to the next. Lengths are the hip-to-
    foot distance as a share of ``leg_m``."""
    c = np.asarray(c, dtype=bool)
    f, h, y = (np.asarray(a, dtype=float) for a in (foot, hip, yaw))
    T = len(c)
    L = np.linalg.norm(f - h, axis=-1) / leg_m                                       # (T, 4)
    ahead = np.stack([np.cos(y), np.sin(y)], -1)
    px = ((f[..., :2] - h[..., :2]) * ahead[:, None]).sum(-1)                      # foot ahead of hip, m
    pz = f[..., 2] - h[..., 2]
    nan4 = lambda: np.full(4, np.nan)                                              # noqa: E731
    td_l, lo_l, st_min, sw_min, tuck, lift, cons = (nan4() for _ in range(7))
    for j in range(4):
        a, b = _runs(c[:, j])
        whole = (a > 0) & (b < T)
        a, b = a[whole], b[whole]
        if len(a) < 2:
            continue
        td_l[j], lo_l[j] = np.median(L[a, j]), np.median(L[b - 1, j])
        st_min[j] = np.median([L[s:e, j].min() for s, e in zip(a, b)])
        sw = [(L[e:s, j].min(), L[e - 1, j] - L[e:s, j].min(), f[e:s, j, 2].max() - f[s, j, 2])
              for e, s in zip(b[:-1], a[1:]) if s > e]
        if sw:
            sw = np.asarray(sw)
            sw_min[j], tuck[j], lift[j] = np.median(sw[:, 0]), np.median(sw[:, 1]), np.median(sw[:, 2]) / leg_m
    strides = touchdowns(c[:, FL])
    paths = []
    for s, e in zip(strides[:-1], strides[1:]):
        x = np.linspace(s, e, PATH_K, endpoint=False)
        idx = np.arange(s, e + 1)
        paths.append(np.stack([np.interp(x, idx, q[s:e + 1, j]) for j in range(4) for q in (px, pz)], 0))  # (8, K)
    if len(paths) >= 3:
        P = np.asarray(paths)                                                        # (n, 8, K)
        centred = P - P.mean(-1, keepdims=True)
        mean = centred.mean(0)
        for j in range(4):
            m = mean[2 * j:2 * j + 2].ravel()
            r = []
            for p in centred:
                v = p[2 * j:2 * j + 2].ravel()
                den = np.linalg.norm(v) * np.linalg.norm(m)
                r.append(float(v @ m / den) if den > 0 else np.nan)
            cons[j] = np.nanmedian(r)
    fa, fb = _runs(np.asarray(flight, dtype=bool))
    fa = fa[(fa > 0) & (fb < T)]
    per = [int(((fa >= s) & (fa < e)).sum()) for s, e in zip(strides[:-1], strides[1:])]
    gathered = []
    for t in fa:
        last = [np.flatnonzero(c[:t, j])[-1] if c[:t, j].any() else -1 for j in range(4)]
        gathered.append(int(np.argmax(last)) in (FR, FL))
    out = {"leg_len_td_leg": td_l.tolist(), "leg_len_lo_leg": lo_l.tolist(), "leg_len_stance_min_leg": st_min.tolist(),
           "leg_len_swing_min_leg": sw_min.tolist(), "tuck_leg": tuck.tolist(), "tuck": _pair(tuck),
           "lift_share_leg": lift.tolist(), "path_consistency_leg": cons.tolist(),
           "path_consistency": float(np.nanmean(cons)) if np.isfinite(cons).any() else float("nan")}
    if per:
        out["flights_per_stride"] = float(np.median(per))
        out["one_flight_share"] = float(np.mean(np.asarray(per) == 1))
    if gathered:
        out["gathered_share"] = float(np.mean(gathered))
    return out


def _pair(x, front=(FR, FL), rear=(RR, RL)) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x[list(front)])), float(np.nanmean(x[list(rear)]))


def look(contact, dt: float = PHYS_DT, height=None, position=None, foot=None, hip=None, yaw=None) -> dict:
    """What the eye sees, for one robot over its window (module docstring, "look"). ``contact`` (T, 4) bool (FR, FL,
    RR, RL); ``height`` (T,) m; ``position`` (T, 12) servo positions, rad (FR, FL, RR, RL x abduction, hip, knee);
    ``foot`` and ``hip`` (T, 4, 3) the foot sites and the hip pitch axes in the world, m; ``yaw`` (T,) rad. Each part
    is skipped when its inputs are missing."""
    raw = debounce(contact, dt)
    c = drop_scuffs(raw)
    T = len(c)
    r = {}
    td = [touchdowns(c[:, j]) for j in range(4)]
    fa, fb = _runs(~raw.any(1))
    fa, fb = fa[(fa > 0) & (fb < T)], fb[(fa > 0) & (fb < T)]       # whole flights only
    strides = td[FL] if len(td[FL]) >= 2 else np.array([0, T])
    longest = []
    for a, b in zip(strides[:-1], strides[1:]):
        lo, hi = np.maximum(fa, a), np.minimum(fb, b)
        longest.append(float(np.clip(hi - lo, 0, None).max() * dt) if len(fa) else 0.0)
    r["long_flight_ms"] = 1000.0 * float(np.median(longest)) if longest else 0.0
    r["flights_per_s"] = len(fa) / (T * dt)
    if height is not None:
        z = np.asarray(height, dtype=float)
        n_pre = int(round(PRE_S / dt))
        rise = [z[a:b].max() - z[a] for a, b in zip(fa, fb)]
        push = [z[a:b].max() - z[a - n_pre:a].mean() for a, b in zip(fa, fb) if a >= n_pre]
        r["flight_rise_mm"] = 1000.0 * float(np.median(rise)) if rise else 0.0
        r["flight_rise_p90_mm"] = 1000.0 * float(np.percentile(rise, 90)) if rise else 0.0
        r["push_rise_mm"] = 1000.0 * float(np.median(push)) if push else 0.0
        r["body_height_mm"] = 1000.0 * float(np.median(z))
    if position is not None:
        q = np.asarray(position, dtype=float)
        sweep = np.degrees(np.percentile(q, 95, 0) - np.percentile(q, 5, 0))         # (12,)
        hip_leg, knee_leg = sweep[1::3], sweep[2::3]
        r["hip_sweep_leg_deg"], r["knee_sweep_leg_deg"] = hip_leg.tolist(), knee_leg.tolist()
        r["hip_sweep_deg"], r["knee_sweep_deg"] = _pair(hip_leg), _pair(knee_leg)
        pair_diff = lambda x, a, b: abs(x[a] - x[b]) / max(0.5 * (x[a] + x[b]), 1e-9)   # noqa: E731
        r["lr_sweep_diff"] = float(max(pair_diff(hip_leg, FR, FL), pair_diff(hip_leg, RR, RL)))
        w = np.diff(q[:, [1, 2, 4, 5, 7, 8, 10, 11]], axis=0) / dt
        if len(w) > 100:
            p = np.abs(np.fft.rfft(w - w.mean(0), axis=0)) ** 2
            fr = np.fft.rfftfreq(len(w), dt)
            r["hf_share"] = float(p[fr > HF_HZ].sum() / max(p[fr > 0.5].sum(), 1e-12))
    if all(len(t) >= 2 for t in td):
        duty = [float(c[t[0]:t[-1], j].mean()) for j, t in enumerate(td)]
        r["lr_duty_diff"] = float(max(abs(duty[FR] - duty[FL]), abs(duty[RR] - duty[RL])))
    if foot is not None and hip is not None and yaw is not None:
        f, h, y = (np.asarray(a, dtype=float) for a in (foot, hip, yaw))
        ahead = np.stack([np.cos(y), np.sin(y)], -1)                                   # (T, 2)
        d = ((f[..., :2] - h[..., :2]) * ahead[:, None]).sum(-1)                       # (T, 4) foot ahead of hip, m
        fwd, back, lift = np.full(4, np.nan), np.full(4, np.nan), np.full(4, np.nan)
        stance, pushed, slip = np.full(4, np.nan), np.full(4, np.nan), np.full(4, np.nan)
        for j in range(4):
            a, b = _runs(c[:, j])
            whole = (a > 0) & (b < T)
            if whole.sum() < 2:
                continue
            a, b = a[whole], b[whole]
            fwd[j] = 1000.0 * np.median(d[a, j])
            back[j] = -1000.0 * np.median(d[b - 1, j])
            ground = np.median(f[c[:, j], j, 2])
            swings = [f[e:s, j, 2].max() - ground for e, s in zip(b[:-1], a[1:]) if s > e]
            lift[j] = 1000.0 * np.median(swings) if swings else np.nan
            stance[j] = 1000.0 * dt * np.median(b - a)
            pushed[j] = float((d[b - 1, j] < 0).mean())
            slip[j] = 1000.0 * np.median(np.linalg.norm(f[b - 1, j, :2] - f[a, j, :2], axis=-1))
        r["reach_fwd_mm"], r["reach_back_mm"], r["foot_lift_mm"] = _pair(fwd), _pair(back), _pair(lift)
        r["reach_fwd_leg_mm"], r["reach_back_leg_mm"] = fwd.tolist(), back.tolist()
        r["stance_ms_leg"], r["push_share_leg"], r["slip_mm_leg"] = stance.tolist(), pushed.tolist(), slip.tolist()
        r.update(leg_shape(c, ~raw.any(1), f, h, y))
    return r


def servo_stats(current, duty, speed, resistance, dt: float = PHYS_DT, target=None, position=None) -> dict:
    """One robot's servo load. ``current``, ``duty``, ``speed`` (T, 12) in the robot's joint order (legs FR, FL, RR, RL
    x abduction, hip, knee); ``resistance`` (12,) Ohm."""
    I, d, w = (np.abs(np.asarray(a, dtype=float)) for a in (current, duty, speed))
    out = {"peak_speed": w.max(0).tolist(), "peak_current_a": I.max(0).tolist(),
           "saturated": (d >= SAT_DUTY).mean(0).tolist(),
           "heat_w": (I ** 2 * np.asarray(resistance)[None]).mean(0).tolist()}
    for g in GUARDS_MA:
        out[f"longest_over_{int(g)}ma_s"] = [longest_run(I[:, j] > g / 1000.0) * dt for j in range(I.shape[1])]
    if target is not None and position is not None:
        err = np.asarray(target, dtype=float) - np.asarray(position, dtype=float)
        out["lag_deg"] = np.degrees(np.sqrt((err ** 2).mean(0))).tolist()
    return out


class Recorder:
    """Collects, at every physics step, the feet's contacts, the base's pitch and height and each servo's current,
    duty and speed, for all envs, into preallocated tensors; ``arrays()`` returns them as numpy (T, n, ...).

    It wraps ``env.metrics_manager.compute_substep`` (mjlab calls it after every physics step), and each servo group's
    torque law (``mp4_sim``'s BAM servos): the motor current is the torque over ``kt`` (the model always runs with
    torque on), the duty its ``duty_cycle``."""

    def __init__(self, env, steps: int):
        import torch
        self.env, self.k = env, 0
        n, dev = env.num_envs, env.device
        robot = env.scene["robot"]
        self.order = []                     # (actuator, column in it, joint index 0-11)
        self.R = np.zeros(12)
        self._wrapped, self._wrapped_act = [], []
        self._torque, self._cmd = {}, {}
        for act in robot.actuators:
            bam = act._bam_model
            self._wrap_torque(act)
            for col, name in enumerate(act.target_names):
                leg, role = name.split("_", 1)
                j = LEGS.index(leg) * 3 + {"hip": 0, "thigh": 1}.get(role, 2)
                self.order.append((act, col, j))
                self.R[j] = float(bam.R.value)
        f = lambda *s: torch.zeros(steps, n, *s, device=dev)   # noqa: E731
        self.c, self.pitch, self.z, self.vx, self.yaw = f(4), f(), f(), f(), f()
        self.I, self.duty, self.w, self.tgt, self.pos = f(12), f(12), f(12), f(12), f(12)
        from mp4_rl.common.env import _foot_site_ids
        self._feet = list(_foot_site_ids(env))
        self._hips = robot.find_bodies([f"{leg}_thigh" for leg in LEGS], preserve_order=True)[0]
        self.foot, self.hip = f(4, 3), f(4, 3)
        self.load = BODY_LOAD in env.scene.sensors
        self.fz_feet, self.fz_all, self.fz_leg, self.vz = f(), f(), f(4), f()
        self.weight_n = 9.81 * float(np.sum(env.sim.mj_model.body_mass))
        self.steps = steps
        self._orig = env.metrics_manager.compute_substep
        env.metrics_manager.compute_substep = self._substep

    def _wrap_torque(self, act):
        law = act._bam_model.actuator
        orig = law.compute_torque

        compute = act.compute

        def compute_act(cmd):
            length = act._as_tensor(act._data.actuator_length)[:, act.global_ctrl_ids]
            self._cmd[id(act)] = (cmd.position_target, length)
            return compute(cmd)

        act.compute = compute_act
        self._wrapped_act.append((act, compute))

        def compute_torque(control, torque_enable, q, dq):
            out = orig(control, torque_enable, q, dq)
            self._torque[id(act)] = out
            return out

        law.compute_torque = compute_torque
        self._wrapped.append((law, orig))

    def _substep(self):
        self._orig()
        if self.k >= self.steps:
            return
        import torch
        env, k = self.env, self.k
        robot = env.scene["robot"]
        self.c[k] = (env.scene["feet_contact"].data.found > 0).reshape(env.num_envs, -1)[:, :4]
        q = robot.data.root_link_quat_w                                  # w, x, y, z
        w_, x, y, z = q.unbind(-1)
        self.pitch[k] = torch.asin((2 * (w_ * y - z * x)).clamp(-1.0, 1.0))
        self.yaw[k] = torch.atan2(2 * (w_ * z + x * y), 1 - 2 * (y * y + z * z))
        self.z[k] = robot.data.root_link_pos_w[:, 2]
        self.vx[k] = robot.data.root_link_lin_vel_b[:, 0]
        self.vz[k] = robot.data.root_link_lin_vel_w[:, 2]
        self.foot[k] = robot.data.site_pos_w[:, self._feet]
        self.hip[k] = robot.data.body_link_pos_w[:, self._hips]
        if self.load:
            self.fz_leg[k] = env.scene["feet_contact"].data.force.reshape(env.num_envs, -1, 3)[:, :4, 2]
            self.fz_feet[k] = self.fz_leg[k].sum(-1)
            self.fz_all[k] = env.scene[BODY_LOAD].data.force.reshape(env.num_envs, -1, 3)[..., 2].sum(-1)
        for act, col, j in self.order:
            a = act._bam_model.actuator
            self.I[k, :, j] = self._torque[id(act)][:, col] / act._bam_model.kt.value
            self.duty[k, :, j] = a.duty_cycle[:, col]
            tgt, pos = self._cmd[id(act)]
            self.tgt[k, :, j], self.pos[k, :, j] = tgt[:, col], pos[:, col]
            self.w[k, :, j] = act._as_tensor(act._data.actuator_velocity)[:, act.global_ctrl_ids[col]]
        self.k += 1

    def detach(self):
        self.env.metrics_manager.compute_substep = self._orig
        for law, orig in self._wrapped:
            law.compute_torque = orig
        for act, orig in self._wrapped_act:
            act.compute = orig

    def arrays(self) -> dict:
        k = self.k
        np_ = lambda t: t[:k].cpu().numpy()     # noqa: E731
        return {"contact": np_(self.c).astype(bool), "pitch": np_(self.pitch), "height": np_(self.z),
                "vx": np_(self.vx), "yaw": np_(self.yaw), "current": np_(self.I), "duty": np_(self.duty), "speed": np_(self.w),
                "target": np_(self.tgt), "position": np_(self.pos), "foot": np_(self.foot), "hip": np_(self.hip),
                "resistance": self.R.copy(), "vz": np_(self.vz),
                **({"fz_feet": np_(self.fz_feet), "fz_all": np_(self.fz_all), "fz_leg": np_(self.fz_leg),
                    "weight_n": self.weight_n} if self.load else {})}


def landing(contact, fz_leg, vz, fz_all, weight_n: float, dt: float = PHYS_DT) -> dict:
    """How hard the feet land. Per leg, the peak vertical force in the first ``IMPACT_S`` of each stance, in body
    weights (median and 90th percentile over its touchdowns: ``landing_bw_leg``, ``landing_p90_bw_leg``; the largest
    leg's median ``landing_bw``); the body's downward speed at each touchdown (m/s, median and 90th percentile); and
    the mean vertical load over the window against the weight (``load_over_weight``: about 1 when the body neither
    rises nor sinks on average, a check on the force)."""
    d = debounce(np.asarray(contact, dtype=bool), dt)
    n_imp = max(1, int(round(IMPACT_S / dt)))
    sign = -1.0 if np.mean(fz_all) < 0 else 1.0       # the contact sensor reports support as negative z
    fz_leg, fz_all = sign * np.asarray(fz_leg), sign * np.asarray(fz_all)
    med, p90, vzs = [], [], []
    for j in range(d.shape[1]):
        td = np.flatnonzero(d[1:, j] & ~d[:-1, j]) + 1
        peaks = [fz_leg[t:t + n_imp, j].max() / weight_n for t in td if t + n_imp <= len(d)]
        vzs += [-vz[t] for t in td]
        med.append(float(np.median(peaks)) if peaks else float("nan"))
        p90.append(float(np.percentile(peaks, 90)) if peaks else float("nan"))
    out = {"landing_bw_leg": med, "landing_p90_bw_leg": p90,
           "landing_bw": float(np.nanmax(med)) if np.isfinite(med).any() else float("nan"),
           "load_over_weight": float(np.mean(fz_all) / weight_n)}
    if vzs:
        out["touchdown_vz"], out["touchdown_vz_p90"] = float(np.median(vzs)), float(np.percentile(vzs, 90))
    return out


def robot_metrics(rec: dict, e: int, k0: int, k1: int) -> dict:
    """Robot ``e``'s gait and servo metrics over physics steps [k0, k1)."""
    sl = slice(k0, k1)
    r = analyse(rec["contact"][sl, e], PHYS_DT, rec["pitch"][sl, e], rec["height"][sl, e])
    r["speed"] = float(rec["vx"][sl, e].mean())
    if "yaw" in rec:
        dyaw = np.diff(np.unwrap(rec["yaw"][sl, e]))
        r["heading_change_deg"] = float(np.degrees(dyaw.sum()))
    if "period_s" in r:
        r["stride_m"] = r["speed"] * r["period_s"]
    r.update(look(rec["contact"][sl, e], PHYS_DT, rec["height"][sl, e], rec["position"][sl, e],
                  rec["foot"][sl, e] if "foot" in rec else None, rec["hip"][sl, e] if "hip" in rec else None,
                  rec["yaw"][sl, e] if "yaw" in rec else None))
    if "fz_all" in rec:
        total = float(rec["fz_all"][sl, e].sum())
        r["nonfoot_load"] = float(1.0 - rec["fz_feet"][sl, e].sum() / total) if abs(total) > 1e-9 else float("nan")
        r.update(landing(rec["contact"][sl, e], rec["fz_leg"][sl, e], rec["vz"][sl, e], rec["fz_all"][sl, e],
                         rec["weight_n"]))
    r["servo"] = servo_stats(rec["current"][sl, e], rec["duty"][sl, e], rec["speed"][sl, e], rec["resistance"],
                             target=rec["target"][sl, e], position=rec["position"][sl, e])
    return r


def summarise(rows: list[dict]) -> dict:
    """Robots at one command: the labels counted, the gait numbers' medians, the servo numbers' worst case."""
    out = {"robots": len(rows), "labels": {}}
    for r in rows:
        out["labels"][r["label"]] = out["labels"].get(r["label"], 0) + 1
    for k in ("flight", "cadence_hz", "duty", "front_split", "rear_split", "rear_order", "front_order", "diag_split",
              "rear_lag", "regularity",
              "pitch_amp_deg", "pitch_lock",
              "bounce_mm", "speed", "stride_m") + LOOK_KEYS:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = np.median(np.asarray(v, dtype=float), 0).tolist() if np.ndim(v[0]) else float(np.median(v))
    hc = [abs(r["heading_change_deg"]) for r in rows if "heading_change_deg" in r]
    if hc:
        out["abs_heading_change_deg"] = float(np.median(hc))
    sv = [r["servo"] for r in rows]
    for k in sv[0]:
        arr = np.asarray([s[k] for s in sv])
        out[k] = (arr.mean(0) if k in ("heat_w", "lag_deg") else arr.max(0)).round(4).tolist()
    return out


def checkpoint_env(args, n: int, episode_s: float):
    """A training checkpoint's actor and its own run's environment (``train.build_env`` on the run's argv, as
    ``train.run_env``): its observations (a gait schedule's clock included), with fixed commands, no pushes
    and no curriculum."""
    from mjlab.envs import ManagerBasedRlEnv

    from mp4_rl.common.actor import load_actor
    from mp4_rl.skills.walker.train import run_env
    ck = Path(args.checkpoint).resolve()
    b, _ = run_env(ck, n, args.device, args.seed)
    cfg = b.env_cfg
    cfg.episode_length_s = episode_s + 2.0
    for k in list(cfg.events):
        # starts: the stand, as the robot; no drawn calibration errors (a tool adds its own)
        if any(w in k for w in ("push", "kick", "topple", "start_on_stride", "cal_random")):
            cfg.events.pop(k)
    for k in ("sprint", "command_range", "terrain_levels", "family_levels"):
        cfg.curriculum.pop(k, None)
    add_body_load_sensor(cfg)
    return load_actor(ck, device=args.device), ManagerBasedRlEnv(cfg=cfg, device=args.device)


def measure(args) -> dict:
    """Run ``args.policy`` at each of ``args.speeds`` on ``args.per`` robots, recording every physics step."""
    import torch

    from mp4_rl.common.heading import pi_step
    from mp4_rl.skills.walker.eval import omni
    from mp4_rl.skills.walker.eval import sprint
    from mp4_rl.skills.walker.eval import terrain as te
    speeds = tuple(float(v) for v in args.speeds)
    n = len(speeds) * args.per
    extra = float(getattr(args, "hold", 0.0) or 0.0)
    if getattr(args, "checkpoint", None):
        pol, env = checkpoint_env(args, n, args.seconds + extra + 1.0)
    else:
        pol, env, _ = sprint.make_env(args, n, args.seconds + extra + 1.0, max(speeds) * args.seconds, body_load=True)
    C = torch.tensor([(speeds[i % len(speeds)], 0.0, 0.0) for i in range(n)], dtype=torch.float32, device=env.device)
    hold = float(getattr(args, "hold", 0.0) or 0.0)
    vx_set = C[:, 0].clone()
    if hold > 0:
        C[:, 0] = 0.0
    cmd = omni.pin_commands(env, C)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    psi0 = te.yaw_of(robot.data.root_link_quat_w).clone()
    integ = torch.zeros(n, device=env.device)
    steps = int(round((args.seconds + hold) / DT))
    k_hold = int(round(hold / DT))
    sub = int(round(DT / PHYS_DT))
    rec = Recorder(env, steps * sub)
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    first_fall = np.full(n, steps * sub)
    with torch.no_grad():
        for k in range(steps):
            if hold > 0 and k == k_hold:                 # the robot stood still this long; now the command
                C[:, 0] = vx_set
                cmd.vel_command_b[:, 0] = vx_set
                cmd.is_standing_env[:] = (C == 0).all(-1)
                if hasattr(cmd, "vx_target"):
                    cmd.vx_target[:] = vx_set
                    cmd._ramping[:] = False
            if args.heading_loop:
                wz, integ = pi_step(te.wrap(psi0 - te.yaw_of(robot.data.root_link_quat_w)), integ, DT,
                                    wz_max=sprint.LOOP_WZ_MAX)
                C[:, 2] = wz
                cmd.vel_command_b[:, 2] = wz
            a = pol(obs["actor"])
            if getattr(env.action_manager.get_term("servo"), "feedforward", None) is None:
                a = a.clamp(-1.0, 1.0)      # a stride fed forward is added before the servo action's own clamp
            obs, _, term, _, _ = env.step(a)
            new = (term & ~fell).cpu().numpy()
            first_fall[new] = (k + 1) * sub
            fell |= term
    rec.detach()
    arr = rec.arrays()
    env.close()
    k0 = int(round((SETTLE_S + hold) / PHYS_DT))
    res = {"policy": str(args.policy or args.checkpoint), "seed": args.seed, "seconds": args.seconds, "settle_s": SETTLE_S,
           "heading_loop": bool(args.heading_loop), "rows": []}
    for i, v in enumerate(speeds):
        ids = [e for e in range(n) if e % len(speeds) == i]
        rows = [robot_metrics(arr, e, k0, int(first_fall[e])) for e in ids if first_fall[e] - k0 > 1000]
        row = {"command": v, "fell": int(sum(first_fall[e] < steps * sub for e in ids))}
        if rows:
            row.update(summarise(rows))
            keep = ("label", "flight", "cadence_hz", "duty", "duty_per_leg", "touchdowns_per_leg", "front_split", "rear_split", "rear_order", "front_order", "diag_split", "lateral_split",
                    "rear_lag", "regularity", "sync", "pitch_amp_deg", "speed", "heading_change_deg", "hip_sweep_leg_deg",
                    "knee_sweep_leg_deg", "reach_fwd_leg_mm", "reach_back_leg_mm") + LOOK_KEYS
            row["per_robot"] = [{k: r[k] for k in keep if k in r} for r in rows]
        res["rows"].append(row)
    return res


def table(res: dict) -> str:
    head = ("| command | label | flight | cadence | duty | rear lag | pitch amp | lock | bounce | speed | fell |"
            " longest flight ms | rise mm | hip sweep F/R | knee sweep F/R | reach fwd F/R mm | reach back F/R mm |")
    lines = [head, "|" + "---|" * 17]
    for r in res["rows"]:
        lab = ", ".join(f"{k} {v}" for k, v in r.get("labels", {}).items())
        g = lambda k, f="{:.2f}": f.format(r[k]) if k in r else "-"     # noqa: E731
        two = lambda k: "/".join(f"{x:.0f}" for x in r[k]) if k in r else "-"    # noqa: E731
        lines.append(f"| {r['command']:.2f} | {lab} | {g('flight')} | {g('cadence_hz', '{:.1f}')} | {g('duty')} | "
                     f"{g('rear_lag')} | {g('pitch_amp_deg', '{:.1f}')} | {g('pitch_lock')} | "
                     f"{g('bounce_mm', '{:.0f}')} | {g('speed')} | {r['fell']} | {g('long_flight_ms', '{:.0f}')} | "
                     f"{g('flight_rise_mm', '{:.1f}')} | {two('hip_sweep_deg')} | {two('knee_sweep_deg')} | "
                     f"{two('reach_fwd_mm')} | {two('reach_back_mm')} |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy", help="an exported policy folder (policy.npz)")
    src.add_argument("--checkpoint", help="a training checkpoint (model_<k>.pt, its run's config.json beside it), "
                                          "measured in its run's own environment")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.35, 0.5, 0.7])
    ap.add_argument("--per", type=int, default=4, help="robots per speed")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--hold", type=float, default=0.0,
                    help="s standing at a zero command first, as the robot's runner holds (a policy that stands at zero)")
    ap.add_argument("--tile", type=float, default=40.0)
    ap.add_argument("--friction", type=float, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--heading-loop", action="store_true")
    ap.add_argument("--tilt-limit", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--json")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    res = measure(args)
    print(table(res))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
