"""A gait clock and a contact schedule for the walker task: run a chosen footfall pattern (a bound, a gallop) at a fixed
stride frequency, optionally tracking a reference motion (``train.py --gait-schedule``).

- **The clock** (``obs_clock``): sin and cos of 2 pi phi, phi = (phi0 + f t) mod 1, t the episode's time and phi0 drawn
  at each reset; in the actor's and the critic's observations, without noise or delay. It is the firmware's ``clock``
  input (sin, cos of 2 pi f t from the start of a run), which has no phase offset: the random phi0 teaches the policy
  to run from any phase.
- **The schedule** (``r_contact_schedule``): each foot's desired contact C in [0, 1] from the clock: foot j stands
  while ((phi - offset_j) mod 1) < ``duty``, smoothed at both edges by a normal CDF of width ``sigma`` (a share of the
  stride; Margolis & Agrawal, "Walk These Ways", arXiv 2212.03238). Paid per foot (``schedule_pay``):
  (1 - C) exp(-|F|^2 / force_std^2) (no force in the swing) and C (1 - exp(-|F|^2 / force_std^2)) exp(-|v|^2 /
  vel_std^2) (in the stance: on the ground, and still), averaged over the feet. The stance pay needs the ground: a
  foot held still in the air earns nothing.
  Offsets (FR, FL, RR, RL): ``GAITS``. A pronk or a trot meets half of a bound's schedule at best.
- **A foot kept in the air** (``r_long_air``, off unless ``long_air_weight``): each foot in the air longer than
  ``long_air_s`` (a full stride at 4 Hz) is charged; it stops a policy carrying a leg.
- **Even loads** (``r_load_balance``, off unless ``balance_weight``): each foot's load averaged over about a second
  (an exponential average of its contact force, time constant ``balance_tau``); the left and right feet of each pair
  are charged for the squared difference, in units of a quarter of the robot's weight (about 1 N on the SKU1). A
  bound, a half-bound and a gallop load both sides alike over a second; a limp does not.
- **Even motion** (``r_sweep_balance``, off unless ``sweep_balance_weight``): each hip's and knee's speed |dq/dt|,
  averaged over about a second (time constant ``balance_tau``); the left and right joints of each pair are charged
  for the squared difference, as a share of the pair's mean. A leg held still beside a moving one pays the most; even
  loads (``r_load_balance``) do not catch it.
- **The heading held** (``r_heading``, off unless ``heading_weight``): on the robots whose command holds a heading
  (the robot's PI loop), exp(-(heading error / ``heading_std``)^2). Unlike a yaw-rate term it still pays to turn back
  once the loop's turn command is at its cap.
- **Custom timing** (``touchdowns``): each foot's touchdown phase instead of the gait's. A gathered bound, (0, 0, 0.7, 0.7)
  at duty 0.3: the front pair stands 0-0.3, the rear 0.7-1.0, and one flight (0.3-0.7) follows the front pair's lift-off.
- **Rise in flight** (``r_rise``, off unless ``rise_weight``): while all four feet are off the ground and the schedule
  wants them up, the base's height above its height at take-off, as a share of ``rise_cap`` (capped at 1). Standing
  tall with the feet down earns nothing; a crouch before take-off earns nothing either.
- **Reach** (``r_reach``, off unless ``reach_weight``): at each foot's lift-off, how far the foot travelled backwards
  under its hip during the stance (from where it landed to where it leaves, along the body's heading), as a share of
  twice ``reach_target`` (capped at 1): a foot landing ``reach_target`` ahead and leaving as far behind earns it all.
  A leg held still ahead of its hip earns nothing. Normalised so that every foot doing so every stride pays 1 per
  second.
- **Push** (``r_push``, off unless ``push_weight``): each foot's stances followed at the physics rate (1 ms; a
  ``PushTracker`` on the env's per-step hook, since a stance of 50-150 ms spans only a few policy steps). A stance
  earns the product of three shares, each capped at 1: how far the foot landed ahead of its hip and how far it left
  behind it, each against half the travel the command allows (commanded speed x ``duty`` / ``clock_hz``, at least
  ``push_floor``), and how long it stood against the scheduled stance (``duty`` / ``clock_hz``). So a stance must
  sweep through the hip, as an animal's does: a tap ahead of the hip, a foot planted behind it and a foot held still
  earn nothing, and splitting a stance into quick taps earns no more than one stance. As the gait meter debounces
  (``eval.run_metrics.debounce``), a stance ends only after 20 ms off the ground and counts only if it spans 20 ms or
  more; stances begun in an episode's first step earn nothing. Normalised as the reach. With ``push_graded`` = L > 0
  the two distance shares are graded instead of clipped at the hip: landing earns from L behind the hip (0) to the
  target ahead (1), leaving from L ahead (0) to the target behind (1), so a stance that ends a little ahead of the hip
  still earns something and the pay has a slope to climb.
- **Mechanical power** (``r_power``, off unless ``power_weight``): the servos' summed |torque x speed| (W), as in Fu et
  al., arXiv 2111.01674: it favours slower, longer strides over fast tapping without shrinking them.
- **Style** (``walker.style.StyleReward``, off unless ``style``): an adversarial motion prior on reference clips (a
  list of .npz in the reference format), weight ``style_weight``.
- **Off** (``DROPPED``): the walker's penalties on vertical speed and on roll and pitch rate, its pay for air time
  (all three fight a bound), and its stand-still term (the clock runs at a zero command; on the robot too).
- **A reference** (``r_reference``, optional): joint targets and body pitch over one stride, phase-locked to the clock
  (``phase`` 0 = the front pair's touchdown); each robot follows the reference whose speed is nearest its command.
  Paid exp(-mean((q - q_ref)^2) / ref_std^2) and exp(-(pitch - pitch_ref)^2 / pitch_std^2), averaged; a reference
  that also carries the body's height (``height``, (G, K) m above the floor) adds, with ``height_std`` > 0,
  exp(-(z - z_ref)^2 / height_std^2) to the average (the base's height above its env's origin). With
  ``reference_decay_iters`` its weight falls linearly over that many training rounds to ``reference_floor`` of
  itself (rounds counted by the environment's step counter, which a resumed run continues from its parent's
  round), never to 0: a reference to begin from, then the task (Bogdanovic et al., arXiv
  2107.06629; Sood et al., arXiv 2310.05714).

Weights are per second, as every walker weight (mjlab scales by the step).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch

LEGS = ("FR", "FL", "RR", "RL")
GAITS = {   # touchdown phase of each foot (FR, FL, RR, RL), a share of the stride
    "bound": (0.0, 0.0, 0.5, 0.5),
    "gallop": (0.15, 0.0, 0.5, 0.65),       # rotary: FL, FR, then RR, RL; each pair 0.15 apart
    "pronk": (0.0, 0.0, 0.0, 0.0),
    "trot": (0.0, 0.5, 0.5, 0.0),
}
DROPPED = ("lin_vel_z", "ang_vel_xy", "air_time", "stand_still")


@dataclass
class ScheduleOptions:
    gait: str = "bound"
    clock_hz: float = 4.0
    duty: float = 0.35
    duty_rear: float | None = None  # the rear feet's own share in the footfall pay (None: ``duty``)
    sigma: float = 0.07
    weight: float = 3.0
    force_std: float = 0.25         # N (a standing SKU1's foot carries about 1 N)
    vel_std: float = 0.10           # m/s
    reference: str | None = None    # an .npz from a reference maker (``REF_KEYS``)
    reference_weight: float = 2.0
    ref_std: float = 0.25           # rad
    pitch_std: float = 0.15         # rad
    height_std: float = 0.0         # m; > 0: pay the body's height too (a reference with ``height``)
    long_air_weight: float = 0.0    # < 0: charge a foot in the air longer than long_air_s
    long_air_s: float = 0.25
    stance_share_weight: float = 0.0   # < 0: charge a rear foot's share of time on the ground above stance_share_rear
    stance_share_rear: float = 0.32
    stance_share_tau: float = 0.3      # s: the share is an exponential average of the foot's contact
    balance_weight: float = 0.0     # < 0: charge uneven left / right loads within a pair
    balance_tau: float = 1.0        # s
    heading_weight: float = 0.0     # > 0: pay for holding the commanded heading
    heading_std: float = 0.3        # rad
    touchdowns: tuple = ()          # each foot's touchdown phase (FR, FL, RR, RL); () : the gait's
    rise_weight: float = 0.0        # > 0: pay the base's rise above take-off in a scheduled flight
    rise_cap: float = 0.03          # m
    reach_weight: float = 0.0       # > 0: pay each stance's travel under the hip (full at 2 x reach_target)
    reach_target: float = 0.03      # m
    push_weight: float = 0.0        # > 0: pay each stance that sweeps through the hip (lands ahead, leaves behind)
    push_floor: float = 0.01        # m: the least distance ahead and behind asked for, whatever the command
    push_graded: float = 0.0        # m: > 0 grades the push's distance shares from this far on the wrong side
    power_weight: float = 0.0       # < 0: charge the servos' mechanical power
    sweep_balance_weight: float = 0.0   # < 0: charge uneven left / right joint motion within a pair
    reference_decay_iters: int = 0  # > 0: the reference's weight falls over this many rounds
    reference_floor: float = 0.25   # to this share of itself
    style: tuple = ()               # reference clips (.npz) for the style reward
    style_weight: float = 0.0
    style_lr: float = 1e-4          # the discriminator's learning rate
    style_gp: float = 5.0           # its gradient penalty
    footfall_balanced: bool = False # the footfall pay weighs stance and flight equally (``schedule_pay_balanced``)
    residual_stride: str | None = None  # a stride network (``StrideNet`` file) added to the policy's action
    start_on_stride: float = 0.0    # the share of episodes that start on the reference stride (needs ``reference``)
    ref_lag: float = 0.0            # the reference pay compares with the stride this share of a stride earlier (the
                                    # plant's lag from command to joint: about 0.16 at 4 Hz on the SKU1)
    touchdown_weight: float = 0.0   # > 0: pay each touchdown (after ``touchdown_min_air`` s in the air) by how close
    touchdown_std: float = 0.06     # to its scheduled phase (+ ``touchdown_lag``) it lands, exp(-(d / std)^2)
    touchdown_lag: float = 0.22     # share of a stride: the plant's lag, as ``ref_lag``
    touchdown_min_air: float = 0.1  # s
    tap_weight: float = 0.0         # < 0: charge each touchdown after less than ``tap_max_air`` of a stride in the air
    tap_max_air: float = 0.4        # share of a stride (a foot tapping the ground again within one stride)
    tap_min_air: float = 0.0        # s: shorter air is contact chatter at landing, not a tap
    schedule_lag: float = 0.0       # the footfall pay compares the feet with the schedule this share of a stride
                                    # earlier (the plant's lag, as ``ref_lag`` for the reference)
    residual_scale: float = 1.0     # with a stride fed forward: the policy's corrections to the hips and knees scaled
    residual_scale_abd: float = 1.0 # with a stride fed forward: the policy's corrections to the abductions scaled
    residual_scale_knee_rear: float | None = None   # the same for the rear knees (None: residual_scale)
    stand_fade: tuple = ()          # (lo, hi) m/s: below the forward command ``hi`` the gait's pays fade to standing's,
                                    # all standing at or below ``lo`` (``stand_gate``); () = always the gait
    stand_weight: float = 0.0       # > 0 with ``stand_fade``: pay standing still (feet loaded, joints and body still)
    stand_still_weight: float = 0.0  # < 0 with ``stand_fade``: charge the joints' mean squared speed at the stand's share
    stand_vel_std: float = 0.5      # rad/s: the stand pay's joint speed tolerance (mean square over the joints)
    stand_graded: bool = False      # the stand pay as a mean of its parts (each graded) instead of their product, so
                                    # that a robot stepping in place is paid for stepping less
    roll_weight: float = 0.0        # > 0: pay a level body side to side, exp(-(roll / roll_std)^2)
    roll_std: float = 0.05          # rad
    offsets: tuple = field(default=())

    def __post_init__(self):
        if self.gait not in GAITS:
            raise ValueError(f"gait: one of {sorted(GAITS)}, not {self.gait!r}")
        if not 0.0 < self.clock_hz <= 10.0:
            raise ValueError("clock_hz: 0 < f <= 10 (the firmware's clock input)")
        if not 0.0 < self.duty < 1.0:
            raise ValueError("duty: in (0, 1)")
        if self.duty_rear is not None and not 0.0 < self.duty_rear < 1.0:
            raise ValueError("duty_rear: in (0, 1)")
        if self.touchdowns:
            if len(self.touchdowns) != 4 or not all(0.0 <= float(x) < 1.0 for x in self.touchdowns):
                raise ValueError("touchdowns: four phases in [0, 1) (FR, FL, RR, RL)")
            self.touchdowns = tuple(float(x) for x in self.touchdowns)
        self.offsets = tuple(self.touchdowns or GAITS[self.gait])
        if self.push_floor <= 0.0:
            raise ValueError("push_floor: > 0 m")
        if not 0.0 < self.reference_floor <= 1.0:
            raise ValueError("reference_floor: in (0, 1]")
        if not 0.0 <= self.start_on_stride <= 1.0:
            raise ValueError("start_on_stride: a share in [0, 1]")
        if self.start_on_stride and not self.reference:
            raise ValueError("start_on_stride: needs a reference")
        if not 0.0 <= self.ref_lag < 1.0:
            raise ValueError("ref_lag: a share of the stride in [0, 1)")
        if not 0.0 <= self.schedule_lag < 1.0:
            raise ValueError("schedule_lag: a share of the stride in [0, 1)")
        if not 0.0 < self.residual_scale <= 1.0:
            raise ValueError("residual_scale: in (0, 1]")
        if not 0.0 < self.residual_scale_abd <= 1.0:
            raise ValueError("residual_scale_abd: in (0, 1]")
        if self.residual_scale_knee_rear is not None and not 0.0 < self.residual_scale_knee_rear <= 1.0:
            raise ValueError("residual_scale_knee_rear: in (0, 1]")
        if self.stand_fade:
            if len(self.stand_fade) != 2 or not 0.0 <= float(self.stand_fade[0]) < float(self.stand_fade[1]):
                raise ValueError("stand_fade: (lo, hi) with 0 <= lo < hi")
            self.stand_fade = tuple(float(x) for x in self.stand_fade)
        if self.stand_still_weight and not self.stand_fade:
            raise ValueError("stand_still_weight: needs stand_fade")
        if self.stand_weight and not self.stand_fade:
            raise ValueError("stand_weight: needs stand_fade")

    def record(self) -> dict:
        return asdict(self)


REF_KEYS = ("v", "q_rel", "pitch")      # (G,), (G, K, 12) rad about the policy's stand, (G, K) rad


def _phi0(env) -> torch.Tensor:
    if not hasattr(env, "clock_phi0"):
        env.clock_phi0 = torch.rand(env.num_envs, device=env.device)
    return env.clock_phi0


def phase(env, clock_hz: float) -> torch.Tensor:
    """(n,) the clock's phase in [0, 1)."""
    t = env.episode_length_buf.float() * env.step_dt
    return (_phi0(env) + clock_hz * t) % 1.0


def stand_gate(vx: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """The gait's share at forward commands ``vx``: 0 (stand) at or below ``lo``, 1 (the gait) at or above ``hi``, a
    smoothstep between."""
    x = ((vx.abs() - lo) / (hi - lo)).clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _gate(env, fade, command_name: str = "twist"):
    """(n,) each robot's gait share (``stand_gate`` of its forward command), or None without a fade."""
    if not fade:
        return None
    return stand_gate(env.command_manager.get_command(command_name)[:, 0], *fade)


def reset_clock(env, env_ids, **_):
    """A reset event: a new random phase for the robots ``env_ids``."""
    p = _phi0(env)
    p[env_ids] = torch.rand(len(env_ids), device=env.device)


def obs_clock(env, clock_hz: float) -> torch.Tensor:
    a = 2.0 * math.pi * phase(env, clock_hz)
    return torch.stack((torch.sin(a), torch.cos(a)), -1)


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def desired_contact(phi: torch.Tensor, offsets, duty, sigma: float) -> torch.Tensor:
    """(n, 4) smoothed desired contact for clock phases ``phi`` (n,); ``duty`` one share or one per foot."""
    off = torch.as_tensor(offsets, dtype=phi.dtype, device=phi.device)
    duty = torch.as_tensor(duty, dtype=phi.dtype, device=phi.device)
    p = (phi[:, None] - off[None]) % 1.0
    up = lambda x: _norm_cdf(x / sigma)           # noqa: E731
    return up(p) * (1 - up(p - duty)) + up(p - 1.0) * (1 - up(p - 1.0 - duty))


def schedule_pay(c: torch.Tensor, f2: torch.Tensor, v2: torch.Tensor, force_std: float, vel_std: float) -> torch.Tensor:
    """(n,) the schedule's pay from each foot's desired contact ``c``, squared force ``f2`` and speed ``v2`` (n, 4)."""
    loaded = 1.0 - torch.exp(-f2 / force_std ** 2)
    pay = (1 - c) * (1.0 - loaded) + c * loaded * torch.exp(-v2 / vel_std ** 2)
    return pay.mean(-1)


def schedule_pay_balanced(c: torch.Tensor, f2: torch.Tensor, v2: torch.Tensor, force_std: float, vel_std: float,
                          duty) -> torch.Tensor:
    """(n,) as ``schedule_pay``, the stance and the flight weighted equally: the stance share divided by ``duty``, the
    flight share by ``1 - duty``, so that over a stride standing still and keeping every foot up each earn half
    (``duty`` one share or one per foot)."""
    loaded = 1.0 - torch.exp(-f2 / force_std ** 2)
    duty = torch.as_tensor(duty, dtype=c.dtype, device=c.device)
    pay = 0.5 * (1 - c) * (1.0 - loaded) / (1.0 - duty) + 0.5 * c * loaded * torch.exp(-v2 / vel_std ** 2) / duty
    return pay.mean(-1)


def stand_pay(f2: torch.Tensor, v2: torch.Tensor, force_std: float, vel_std: float) -> torch.Tensor:
    """(n,) standing's footfall pay: each foot loaded and still, averaged (1 when all four are)."""
    loaded = 1.0 - torch.exp(-f2 / force_std ** 2)
    return (loaded * torch.exp(-v2 / vel_std ** 2)).mean(-1)


def r_contact_schedule(env, offsets, duty: float, sigma: float, clock_hz: float, force_std: float, vel_std: float,
                       sensor_name: str = "feet_contact", balanced: bool = False, fade=(), lag: float = 0.0):
    from mp4_rl.common.env import _foot_site_ids
    c = desired_contact((phase(env, clock_hz) - lag) % 1.0, offsets, duty, sigma)
    f2 = (env.scene[sensor_name].data.force ** 2).sum(-1)                       # (n, 4)
    v2 = (env.scene["robot"].data.site_lin_vel_w[:, _foot_site_ids(env)] ** 2).sum(-1)
    down = env.scene[sensor_name].data.found.reshape(env.num_envs, -1)[:, :4] > 0
    log = env.extras.setdefault("log", {})
    log["Metrics/schedule_match"] = ((c > 0.5) == down).float().mean()
    log["Metrics/flight"] = (~down.any(-1)).float().mean()
    pay = schedule_pay_balanced(c, f2, v2, force_std, vel_std, duty) if balanced else \
        schedule_pay(c, f2, v2, force_std, vel_std)
    g = _gate(env, fade)
    if g is None:
        return pay
    # below the gait's commands the pay becomes standing's (its own normalisation: 1 for all feet down and still)
    return g * pay + (1.0 - g) * stand_pay(f2, v2, force_std, vel_std)


def r_stand(env, fade, vel_std: float, force_std: float = 0.25, sensor_name: str = "feet_contact",
            graded: bool = False):
    """Standing still, weighted by the stand's share (1 - the gait's): every foot loaded, the joints and the body
    still; ``graded``: the mean of the three (the body within 0.2 m/s) rather than their product."""
    g = _gate(env, fade)
    f2 = (env.scene[sensor_name].data.force[:, :4] ** 2).sum(-1)
    loaded = (1.0 - torch.exp(-f2 / force_std ** 2)).mean(-1)
    robot = env.scene["robot"]
    qd2 = (robot.data.joint_vel ** 2).mean(-1)
    vb2 = (robot.data.root_link_lin_vel_b[:, :2] ** 2).sum(-1)
    if graded:
        return (1.0 - g) * (loaded + torch.exp(-qd2 / vel_std ** 2) + torch.exp(-vb2 / 0.2 ** 2)) / 3.0
    return (1.0 - g) * loaded * torch.exp(-qd2 / vel_std ** 2) * torch.exp(-vb2 / 0.05 ** 2)


def r_stand_still(env, fade):
    """The joints' mean squared speed ((rad/s)^2), weighted by the stand's share (1 - the gait's): a cost without a
    tolerance, so stepping in place costs in proportion and only a still robot pays nothing."""
    g = _gate(env, fade)
    qd2 = (env.scene["robot"].data.joint_vel ** 2).mean(-1)
    return (1.0 - g) * qd2


def r_touchdown(env, offsets, clock_hz: float, std: float, lag: float, min_air: float, fade=(),
                sensor_name: str = "feet_contact"):
    """Each foot's touchdown in the last step, after at least ``min_air`` s in the air, paid exp(-(d / std)^2) for the
    distance d (a share of the stride) between the clock's phase when it landed and its scheduled touchdown plus
    ``lag``; summed over the feet (each foot earns at most 1 a stride). Off at the stand's share (``fade``)."""
    sensor = env.scene[sensor_name]
    st = sensor.data
    first = sensor.compute_first_contact(env.step_dt)[:, :4]
    ok = first & (st.last_air_time[:, :4] >= min_air)
    phi = (phase(env, clock_hz)[:, None] - st.current_contact_time[:, :4] * clock_hz) % 1.0
    target = (torch.as_tensor(offsets, dtype=phi.dtype, device=phi.device) + lag) % 1.0
    d = (phi - target[None] + 0.5) % 1.0 - 0.5
    pay = (ok.float() * torch.exp(-(d / std) ** 2)).sum(-1)
    g = _gate(env, fade)
    return pay if g is None else pay * g


def r_tap(env, clock_hz: float, max_air: float, fade=(), sensor_name: str = "feet_contact", min_air: float = 0.0):
    """Each foot's touchdown in the last step after less than ``max_air`` of a stride in the air (a tap: the foot back
    on the ground within the same stride), counted over the feet, per second (``/ step_dt``: each tap costs the
    weight). Air shorter than ``min_air`` s is not counted: a foot landing often bounces off the ground for a few
    milliseconds. Off at the stand's share (``fade``)."""
    sensor = env.scene[sensor_name]
    first = sensor.compute_first_contact(env.step_dt)[:, :4]
    air = sensor.data.last_air_time[:, :4]
    taps = (first & (air < max_air / clock_hz) & (air >= min_air)).float().sum(-1) / env.step_dt
    g = _gate(env, fade)
    return taps if g is None else taps * g


def r_long_air(env, long_air_s: float, sensor_name: str = "feet_contact"):
    air = env.scene[sensor_name].data.current_air_time[:, :4]
    return (air > long_air_s).float().sum(-1)


def r_stance_share(env, target: float, tau: float, fade=(), sensor_name: str = "feet_contact"):
    """Each rear foot's share of time on the ground (an exponential average of its contact, time constant ``tau``)
    above ``target``, summed over the two rear feet; a new episode's average starts at the target. A blink of contact
    shorter than the average's time constant moves it little, so chatter neither earns nor costs."""
    down = (env.scene[sensor_name].data.found.reshape(env.num_envs, -1)[:, 2:4] > 0).float()     # RR, RL
    if not hasattr(env, "rear_stance_share"):
        env.rear_stance_share = torch.full_like(down, target)
    a = min(1.0, env.step_dt / tau)
    env.rear_stance_share = env.rear_stance_share + a * (down - env.rear_stance_share)
    env.rear_stance_share[env.episode_length_buf <= 1] = target
    over = (env.rear_stance_share - target).clamp(min=0.0).sum(-1)
    g = _gate(env, fade)
    return over if g is None else g * over


def r_load_balance(env, tau: float, unit_n: float = 1.0, sensor_name: str = "feet_contact"):
    f = env.scene[sensor_name].data.force[:, :4].norm(dim=-1)                      # FR, FL, RR, RL
    if not hasattr(env, "foot_load"):
        env.foot_load = f.clone()
    a = min(1.0, env.step_dt / tau)
    env.foot_load = env.foot_load + a * (f - env.foot_load)
    reset = env.episode_length_buf <= 1
    env.foot_load[reset] = f[reset].mean(-1, keepdim=True).expand(-1, 4)    # a new episode starts balanced (a
    L = env.foot_load / unit_n                                               # robot started mid-stride has one foot down)
    return (L[:, 0] - L[:, 1]) ** 2 + (L[:, 2] - L[:, 3]) ** 2


def r_sweep_balance(env, tau: float):
    from mp4_rl.common import mdp
    a = mdp.servo_action(env)
    q = a.true_rel()
    if not hasattr(env, "sweep_prev"):
        env.sweep_prev, env.sweep_speed = q.clone(), torch.zeros_like(q)
    fresh = (env.episode_length_buf <= 1)[:, None]
    w = (q - env.sweep_prev).abs() / env.step_dt
    env.sweep_prev = q.clone()
    k = min(1.0, env.step_dt / tau)
    env.sweep_speed = torch.where(fresh, torch.zeros_like(w), env.sweep_speed + k * (w - env.sweep_speed))
    s = env.sweep_speed.view(-1, 4, 3)[:, :, 1:]                         # (n, legs FR FL RR RL, hip and knee)
    def diff(i, j):
        m = 0.5 * (s[:, i] + s[:, j]) + 0.5                                # rad/s; the 0.5 keeps a still pair quiet
        return (((s[:, i] - s[:, j]) / m) ** 2).sum(-1)
    return diff(0, 1) + diff(2, 3)


def r_heading(env, std: float, command_name: str = "twist"):
    t = env.command_manager.get_term(command_name)
    err = torch.atan2(torch.sin(t.heading_target - t.robot.data.heading_w),
                      torch.cos(t.heading_target - t.robot.data.heading_w))
    return torch.exp(-(err / std) ** 2) * t.is_heading_env.float()


def _hip_ids(env):
    if not hasattr(env, "_thigh_ids"):
        env._thigh_ids = env.scene["robot"].find_bodies([f"{leg}_thigh" for leg in LEGS], preserve_order=True)[0]
    return env._thigh_ids


def foot_ahead_of_hip(env) -> torch.Tensor:
    """(n, 4) each foot's distance ahead of its hip (the thigh's pitch axis) along the body's heading, m."""
    from mp4_rl.common.env import _foot_site_ids
    robot = env.scene["robot"]
    d = robot.data.site_pos_w[:, _foot_site_ids(env), :2] - robot.data.body_link_pos_w[:, _hip_ids(env), :2]
    yaw = robot.data.heading_w
    return d[..., 0] * torch.cos(yaw)[:, None] + d[..., 1] * torch.sin(yaw)[:, None]


def r_rise(env, offsets, duty: float, sigma: float, clock_hz: float, cap: float, sensor_name: str = "feet_contact"):
    down = env.scene[sensor_name].data.found.reshape(env.num_envs, -1)[:, :4] > 0
    air = ~down.any(-1)
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    if not hasattr(env, "rise_z0"):
        env.rise_z0, env.rise_air = z.clone(), torch.zeros_like(air)
    fresh = env.episode_length_buf <= 1
    env.rise_air = env.rise_air & ~fresh
    takeoff = air & ~env.rise_air
    env.rise_z0 = torch.where(takeoff, z, env.rise_z0)
    env.rise_air = air
    want = (desired_contact(phase(env, clock_hz), offsets, duty, sigma) < 0.5).all(-1)
    return torch.where(air & want, ((z - env.rise_z0) / cap).clamp(0.0, 1.0), torch.zeros_like(z))


def r_reach(env, target: float, clock_hz: float, sensor_name: str = "feet_contact"):
    down = env.scene[sensor_name].data.found.reshape(env.num_envs, -1)[:, :4] > 0
    d = foot_ahead_of_hip(env)
    if not hasattr(env, "reach_down"):
        env.reach_down, env.reach_td = down.clone(), d.clone()
    fresh = (env.episode_length_buf <= 1)[:, None]
    prev = torch.where(fresh, down, env.reach_down)
    env.reach_down = down
    land, leave = down & ~prev, ~down & prev
    env.reach_td = torch.where(land | fresh, d, env.reach_td)
    sweep = ((env.reach_td - d) / (2.0 * target)).clamp(0.0, 1.0) * leave.float() * (~fresh).float()
    return sweep.sum(-1) / (4.0 * clock_hz * env.step_dt)


PUSH_GAP_STEPS = 20     # physics steps off the ground that still count as the same stance (the meter's 20 ms)
PUSH_MIN_STEPS = 20     # physics steps from touchdown to the last contact for a stance to count


def push_pay(td: torch.Tensor, lift: torch.Tensor, half: torch.Tensor, stood: torch.Tensor,
             graded: float = 0.0) -> torch.Tensor:
    """(n, 4) the push pay of stances that landed ``td`` and left ``lift`` m ahead of their hips (negative: behind),
    for half the expected travel ``half`` (n, 1) m and the share of the scheduled stance they stood ``stood`` (n, 4);
    ``graded`` > 0: each distance share runs from ``graded`` m on the wrong side of the hip (0) to ``half`` (1)."""
    ahead = ((td + graded) / (half + graded)).clamp(0.0, 1.0)
    behind = ((graded - lift) / (half + graded)).clamp(0.0, 1.0)
    return ahead * behind * stood.clamp(0.0, 1.0)


class PushTracker:
    """Each foot's stances at the physics rate, from the env's per-physics-step hook
    (``env.metrics_manager.compute_substep``): where it landed and where it last stood, relative to its hip. The pay
    of the stances that ended accumulates in ``paid`` (n, 4) until ``take()``."""

    def __init__(self, env, duty: float, clock_hz: float, floor: float = 0.01, sensor_name: str = "feet_contact",
                 command_name: str = "twist", graded: float = 0.0):
        n, dev = env.num_envs, env.device
        self.env, self.sensor, self.command = env, sensor_name, command_name
        self.stance_s, self.floor, self.graded = duty / clock_hz, floor, graded
        self.dt = float(getattr(env, "physics_dt", 0.001))
        z = lambda dtype=torch.float32: torch.zeros(n, 4, dtype=dtype, device=dev)   # noqa: E731
        self.stance, self.valid = z(torch.bool), z(torch.bool)
        self.td, self.last, self.paid = z(), z(), z()
        self.steps, self.span, self.up = z(torch.long), z(torch.long), z(torch.long)
        orig = env.metrics_manager.compute_substep

        def substep():
            orig()
            self.step()

        env.metrics_manager.compute_substep = substep

    def half(self) -> torch.Tensor:
        """(n, 1) half the travel each robot's command allows in a scheduled stance, at least ``floor``."""
        v = self.env.command_manager.get_command(self.command)[:, :1].abs()
        return (0.5 * v * self.stance_s).clamp(min=self.floor)

    def step(self, down: torch.Tensor | None = None, d: torch.Tensor | None = None) -> None:
        env = self.env
        if down is None:
            down = env.scene[self.sensor].data.found.reshape(env.num_envs, -1)[:, :4] > 0
        if d is None:
            d = foot_ahead_of_hip(env)
        fresh = (env.episode_length_buf == 0)[:, None]
        self.up = torch.where(down, torch.zeros_like(self.up), self.up + 1)
        land = down & ~self.stance
        self.td = torch.where(land, d, self.td)
        self.steps = torch.where(land, torch.zeros_like(self.steps), self.steps + 1)
        self.span = torch.where(down, self.steps, self.span)
        self.valid = torch.where(land, ~fresh.expand_as(land), self.valid) & ~fresh
        self.stance = self.stance | down
        self.last = torch.where(down, d, self.last)
        ended = self.stance & (self.up >= PUSH_GAP_STEPS)
        counts = ended & self.valid & (self.span >= PUSH_MIN_STEPS)
        pay = push_pay(self.td, self.last, self.half(), (self.span.float() + 1.0) * self.dt / self.stance_s,
                       self.graded)
        self.paid = self.paid + torch.where(counts, pay, torch.zeros_like(pay))
        self.stance = self.stance & ~ended

    def take(self) -> torch.Tensor:
        out, self.paid = self.paid, torch.zeros_like(self.paid)
        return out


def r_push(env, duty: float, clock_hz: float, floor: float = 0.01, sensor_name: str = "feet_contact",
           command_name: str = "twist", graded: float = 0.0):
    if not hasattr(env, "push_tracker"):
        env.push_tracker = PushTracker(env, duty, clock_hz, floor, sensor_name, command_name, graded)
    return env.push_tracker.take().sum(-1) / (4.0 * clock_hz * env.step_dt)


def r_roll(env, std: float):
    """exp(-(roll / std)^2), roll from the projected gravity (a body level side to side earns 1)."""
    g = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-torch.atan2(-g[:, 1], -g[:, 2]) ** 2 / std ** 2)


def r_power(env):
    robot = env.scene["robot"]
    vel = robot.data.data.actuator_velocity[:, robot.data.indexing.ctrl_ids]
    return (robot.data.actuator_force * vel).abs().sum(-1)


def reference_scale(env, decay_iters: int, floor: float, steps_per_iter: int) -> float:
    """The reference's share of its weight now: 1 falling linearly to ``floor`` over ``decay_iters`` rounds."""
    if decay_iters <= 0:
        return 1.0
    it = env.common_step_counter / max(steps_per_iter, 1)
    return max(floor, 1.0 - (1.0 - floor) * it / decay_iters)


class Reference:
    """Phase-indexed reference strides (``REF_KEYS``) on the env's device."""

    def __init__(self, path: str, device):
        import numpy as np
        d = np.load(path)
        missing = [k for k in REF_KEYS if k not in d.files]
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        self.v = torch.as_tensor(d["v"], dtype=torch.float32, device=device)
        self.q = torch.as_tensor(d["q_rel"], dtype=torch.float32, device=device)
        self.pitch = torch.as_tensor(d["pitch"], dtype=torch.float32, device=device)
        self.height = torch.as_tensor(d["height"], dtype=torch.float32, device=device) if "height" in d.files else None
        self.K = self.q.shape[1]

    def at(self, speed: torch.Tensor, phi: torch.Tensor):
        """Each robot's reference joints (n, 12) and pitch (n,) at its commanded ``speed`` and clock phase ``phi``."""
        g = (speed[:, None] - self.v[None]).abs().argmin(-1)
        k = (phi * self.K).long().clamp(max=self.K - 1)
        return self.q[g, k], self.pitch[g, k]

    def height_at(self, speed: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Each robot's reference body height (n,), m above the floor (the reference must carry ``height``)."""
        g = (speed[:, None] - self.v[None]).abs().argmin(-1)
        k = (phi * self.K).long().clamp(max=self.K - 1)
        return self.height[g, k]


def r_reference(env, path: str, clock_hz: float, ref_std: float, pitch_std: float, command_name: str = "twist",
                decay_iters: int = 0, floor: float = 1.0, steps_per_iter: int = 24, height_std: float = 0.0,
                lag: float = 0.0, fade=()):
    from mp4_rl.common import mdp
    if not hasattr(env, "gait_reference"):
        env.gait_reference = Reference(path, env.device)
    cmd = env.command_manager.get_command(command_name)
    phi = (phase(env, clock_hz) - lag) % 1.0          # the joints answer their commands about ``lag`` later
    q_ref, p_ref = env.gait_reference.at(cmd[:, 0], phi)
    gait = _gate(env, fade, command_name)
    if gait is not None:                            # the stride fades to the stand (joints 0 about it, level)
        q_ref, p_ref = q_ref * gait[:, None], p_ref * gait
    q = mdp.servo_action(env).true_rel()
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(g[:, 0], -g[:, 2])
    pay = torch.exp(-((q - q_ref) ** 2).mean(-1) / ref_std ** 2) + torch.exp(-(pitch - p_ref) ** 2 / pitch_std ** 2)
    if height_std > 0.0:
        ref = env.gait_reference
        if ref.height is None:
            raise ValueError(f"{path}: height_std needs a reference with 'height'")
        z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        h = torch.exp(-(z - ref.height_at(cmd[:, 0], phi)) ** 2 / height_std ** 2)
        if gait is not None:                        # the stand's height is the plant's own: not paid
            h = gait * h + (1.0 - gait)
        pay = (pay + h) * (2.0 / 3.0)
    scale = reference_scale(env, decay_iters, floor, steps_per_iter)
    env.extras.setdefault("log", {})["Metrics/reference_scale"] = torch.tensor(scale)
    return 0.5 * pay * scale


def install(cfg, opt: ScheduleOptions, steps_per_iter: int = 24) -> None:
    """Add the clock and the schedule (and the reference) to a walker env config; drop ``DROPPED``."""
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    for group in ("actor", "critic"):
        cfg.observations[group].terms["clock"] = ObservationTermCfg(func=obs_clock, params={"clock_hz": opt.clock_hz})
    cfg.events["clock"] = EventTermCfg(func=reset_clock, mode="reset", params={})
    for k in DROPPED:
        cfg.rewards.pop(k, None)
    cfg.rewards["contact_schedule"] = RewardTermCfg(
        func=r_contact_schedule, weight=opt.weight,
        params={"offsets": opt.offsets, "sigma": opt.sigma, "clock_hz": opt.clock_hz,
                "duty": opt.duty if opt.duty_rear is None else (opt.duty, opt.duty, opt.duty_rear, opt.duty_rear),
                "force_std": opt.force_std, "vel_std": opt.vel_std, "balanced": opt.footfall_balanced,
                "fade": opt.stand_fade, "lag": opt.schedule_lag})
    if opt.touchdown_weight:
        cfg.rewards["touchdown"] = RewardTermCfg(func=r_touchdown, weight=opt.touchdown_weight, params={
            "offsets": opt.offsets, "clock_hz": opt.clock_hz, "std": opt.touchdown_std, "lag": opt.touchdown_lag,
            "min_air": opt.touchdown_min_air, "fade": opt.stand_fade})
    if opt.tap_weight:
        cfg.rewards["tap"] = RewardTermCfg(func=r_tap, weight=opt.tap_weight, params={
            "clock_hz": opt.clock_hz, "max_air": opt.tap_max_air, "fade": opt.stand_fade, "min_air": opt.tap_min_air})
    if opt.long_air_weight:
        cfg.rewards["long_air"] = RewardTermCfg(func=r_long_air, weight=opt.long_air_weight,
                                                params={"long_air_s": opt.long_air_s})
    if opt.stance_share_weight:
        cfg.rewards["stance_share"] = RewardTermCfg(func=r_stance_share, weight=opt.stance_share_weight, params={
            "target": opt.stance_share_rear, "tau": opt.stance_share_tau, "fade": opt.stand_fade})
    if opt.balance_weight:
        cfg.rewards["load_balance"] = RewardTermCfg(func=r_load_balance, weight=opt.balance_weight,
                                                    params={"tau": opt.balance_tau})
    if opt.heading_weight:
        cfg.rewards["heading"] = RewardTermCfg(func=r_heading, weight=opt.heading_weight,
                                               params={"std": opt.heading_std})
    if opt.reference:
        cfg.rewards["reference"] = RewardTermCfg(
            func=r_reference, weight=opt.reference_weight,
            params={"path": opt.reference, "clock_hz": opt.clock_hz, "ref_std": opt.ref_std,
                    "pitch_std": opt.pitch_std, "decay_iters": opt.reference_decay_iters, "height_std": opt.height_std,
                    "floor": opt.reference_floor, "steps_per_iter": steps_per_iter, "lag": opt.ref_lag,
                    "fade": opt.stand_fade})
    if opt.rise_weight:
        cfg.rewards["rise"] = RewardTermCfg(func=r_rise, weight=opt.rise_weight, params={
            "offsets": opt.offsets, "duty": opt.duty, "sigma": opt.sigma, "clock_hz": opt.clock_hz, "cap": opt.rise_cap})
    if opt.reach_weight:
        cfg.rewards["reach"] = RewardTermCfg(func=r_reach, weight=opt.reach_weight,
                                             params={"target": opt.reach_target, "clock_hz": opt.clock_hz})
    if opt.push_weight:
        cfg.rewards["push"] = RewardTermCfg(func=r_push, weight=opt.push_weight, params={
            "duty": opt.duty, "clock_hz": opt.clock_hz, "floor": opt.push_floor, "graded": opt.push_graded})
    if opt.style and opt.style_weight:
        from mp4_rl.skills.walker.style import StyleReward
        cfg.rewards["style"] = RewardTermCfg(func=StyleReward, weight=opt.style_weight,
                                             params={"clips": list(opt.style), "lr": opt.style_lr, "w_gp": opt.style_gp})
    if opt.sweep_balance_weight:
        cfg.rewards["sweep_balance"] = RewardTermCfg(func=r_sweep_balance, weight=opt.sweep_balance_weight,
                                                     params={"tau": opt.balance_tau})
    if opt.power_weight:
        cfg.rewards["power"] = RewardTermCfg(func=r_power, weight=opt.power_weight)
    if opt.stand_weight:
        cfg.rewards["stand"] = RewardTermCfg(func=r_stand, weight=opt.stand_weight, params={
            "fade": opt.stand_fade, "vel_std": opt.stand_vel_std, "force_std": opt.force_std,
            "graded": opt.stand_graded})
    if opt.stand_still_weight:
        cfg.rewards["stand_still"] = RewardTermCfg(func=r_stand_still, weight=opt.stand_still_weight,
                                                   params={"fade": opt.stand_fade})
    if opt.roll_weight:
        cfg.rewards["roll"] = RewardTermCfg(func=r_roll, weight=opt.roll_weight, params={"std": opt.roll_std})
    if opt.residual_stride:
        cfg.events["stride"] = EventTermCfg(func=attach_stride, mode="reset", params={
            "path": opt.residual_stride, "clock_hz": opt.clock_hz, "residual_scale": opt.residual_scale,
            "residual_scale_abd": opt.residual_scale_abd, "residual_scale_knee_rear": opt.residual_scale_knee_rear})
    if opt.start_on_stride:
        cfg.actions["servo"].seed_from_measured = True     # the decoder starts where the joints are, as on the robot
        cfg.events["start_on_stride"] = EventTermCfg(func=start_on_stride, mode="reset", params={
            "path": opt.reference, "clock_hz": opt.clock_hz, "share": opt.start_on_stride})


# ------------------------------------------------------------------------------------------- a stride fed forward
class StrideNet(torch.nn.Module):
    """A stride as a small network: (sin, cos) of the clock's phase and the forward command -> servo positions about
    the policy's stand (12, rad). Its depth matches the policy's, so the two can be merged into one network whose
    output is their sum (each layer block-diagonal); added before the decoder's clamp, as on the robot."""

    def __init__(self, hidden=(32, 32, 32)):
        super().__init__()
        dims, layers = (3,) + tuple(hidden), []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ELU()]
        self.mlp = torch.nn.Sequential(*layers, torch.nn.Linear(dims[-1], 12))
        self.hidden = tuple(hidden)

    @staticmethod
    def features(phi: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
        a = 2.0 * math.pi * phi
        return torch.stack((torch.sin(a), torch.cos(a), vx), -1)

    def forward(self, phi: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.features(phi, vx))

    def save(self, path: str, **meta) -> None:
        torch.save({"state_dict": self.state_dict(), "hidden": list(self.hidden), **meta}, path)

    @classmethod
    def load(cls, path: str, device="cpu") -> "StrideNet":
        d = torch.load(path, map_location=device, weights_only=False)
        net = cls(tuple(d["hidden"]))
        net.load_state_dict(d["state_dict"])
        return net.to(device).eval()


def attach_stride(env, env_ids, path: str, clock_hz: float, command_name: str = "twist", residual_scale: float = 1.0,
                  residual_scale_abd: float = 1.0, residual_scale_knee_rear: float | None = None, **_):
    """A reset event (it acts once): the servo action adds the stride network's output, in action units, to the
    policy's before its clamp; with ``residual_scale`` < 1 the policy's own output on the hips and knees is scaled
    first, with ``residual_scale_abd`` < 1 its output on the abductions, with ``residual_scale_knee_rear`` its output on
    the rear knees (exported by scaling those rows of its last layer)."""
    servo = env.action_manager.get_term("servo")
    if getattr(servo, "feedforward", None) is not None:
        return
    net = StrideNet.load(path, env.device)
    for p in net.parameters():
        p.requires_grad_(False)

    def feedforward() -> torch.Tensor:
        vx = env.command_manager.get_command(command_name)[:, 0]
        with torch.no_grad():
            return net(phase(env, clock_hz), vx) / servo.scale
    servo.feedforward = feedforward
    k = residual_k(residual_scale, residual_scale_abd, env.device, residual_scale_knee_rear)
    if bool((k != 1.0).any()):
        servo.residual_scale = k


def residual_k(residual_scale: float, residual_scale_abd: float = 1.0, device="cpu",
               residual_scale_knee_rear: float | None = None) -> torch.Tensor:
    """(12,) the factor on each joint's policy output (abduction, hip, knee per leg; legs FR, FL, RR, RL)."""
    knee_rear = residual_scale if residual_scale_knee_rear is None else residual_scale_knee_rear
    return torch.tensor([residual_scale_abd if i % 3 == 0 else (knee_rear if i in (8, 11) else residual_scale)
                         for i in range(12)], device=device)


def quat_yaw_pitch(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """(n, 4) w, x, y, z: a yaw about z, then a pitch about the body's y (positive: nose down, as the reference's
    ``pitch`` = atan2(g_x, -g_z) of the projected gravity)."""
    cy, sy, cp, sp = torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
    return torch.stack((cy * cp, -sy * sp, cy * sp, sy * cp), -1)


def start_on_stride(env, env_ids, path: str, clock_hz: float, share: float, command_name: str = "twist",
                    speed_range: tuple = (0.25, 0.6), **_):
    """A reset event, after the clock's: a share of the robots ``env_ids`` start on the reference stride at their
    clock's phase (DeepMimic's reference state initialisation, Peng et al. 2018): its joints and their speeds, its
    pitch and body height, moving forward at the commanded speed; the rest from the stand as before."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < share]
    if len(ids) == 0:
        return
    if not hasattr(env, "gait_reference"):
        env.gait_reference = Reference(path, env.device)
    ref, robot = env.gait_reference, env.scene["robot"]
    servo = env.action_manager.get_term("servo")
    phi = _phi0(env)[ids]
    vx = env.command_manager.get_command(command_name)[ids, 0].clamp(*speed_range)
    dphi = 1.0 / ref.K
    q, pitch = ref.at(vx, phi)
    q_next, pitch_next = ref.at(vx, (phi + dphi) % 1.0)
    dt = dphi / clock_hz
    pos = servo.joint_state_from_rel(q, ids)
    vel = (servo.joint_state_from_rel(q_next, ids) - pos) / dt
    robot.write_joint_state_to_sim(pos, vel, joint_ids=servo._jid_all, env_ids=ids)
    yaw = (torch.rand(len(ids), device=env.device) * 2.0 - 1.0) * math.pi
    root = torch.zeros(len(ids), 13, device=env.device)
    root[:, :2] = env.scene.env_origins[ids, :2]
    z = ref.height_at(vx, phi) if ref.height is not None else None
    root[:, 2] = env.scene.env_origins[ids, 2] + (z if z is not None else robot.data.default_root_state[ids, 2])
    root[:, 3:7] = quat_yaw_pitch(yaw, pitch)
    root[:, 7] = vx * torch.cos(yaw)
    root[:, 8] = vx * torch.sin(yaw)
    if z is not None:
        root[:, 9] = (ref.height_at(vx, (phi + dphi) % 1.0) - z) / dt
    w = (pitch_next - pitch) / dt                                           # about the body's y axis
    root[:, 10] = -torch.sin(yaw) * w
    root[:, 11] = torch.cos(yaw) * w
    robot.write_root_state_to_sim(root, ids)
