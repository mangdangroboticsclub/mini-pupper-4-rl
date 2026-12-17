#!/usr/bin/env python3
"""How fast a walking policy runs: a ladder of forward speed commands on flat ground.

    python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --json runs/eval_sprint/ladder.json
    python -m mp4_rl.skills.walker.eval.sprint --policy mp4_rl/skills/walker/policies/sku1 --speeds 0.2 0.4 0.6
    python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --friction 1.5 2.0     # a grippy floor

Each speed of ``--speeds`` (m/s, forward; default 0.2 to 1.4) runs on ``--per`` robots from a stand for ``--seconds``
on one flat tile of ``--tile`` m (the omni evaluation's 4 m tiles are left within two seconds at 1 m/s), measured after
a 2 s settle. Per speed: the mean body-frame forward speed and its ratio to the command, the spread between robots,
the sideways speed, the yaw rate, the largest tilt, the robots that fell, and how straight it ran: how far it ended
off the line it started on (``off line``, m) and how much its heading turned (deg). ``top_speed`` is the fastest mean speed
among the commands on which no robot fell, ``top_tracked`` the fastest command tracked within 10 % without a fall.

The plant is the policy's (its meta's robot, legs, joint limits, stance offset and servo model, as the omni
evaluation's), with the measured observation noise and the randomised plant; ``--friction LO HI`` sets the feet's
friction range (default the evaluation's 0.5-1.3). Open loop by default; ``--heading-loop`` runs the robot's PI heading
loop (cap 0.4 rad/s), as the runner does when no turn is commanded. ``--device cpu`` runs a few robots without a GPU
(slowly: a check, not a result).

``--video FILE.mp4`` instead: one robot, followed by the camera, stands for a second, runs each of ``--speeds`` in turn
(default 0.3, 0.5 and 0.7 m/s; ``--video-seconds`` each, default 3) and stops; each frame shows the command, the
speed and, on a ruler sliding along the bottom, the distance run (the floor is plain). ``--camera DIST ELEV AZIM`` moves the camera (default a side view, 0.6 -12 90; from above: 1.2 -60 90).

    python -m mp4_rl.skills.walker.eval.sprint --policy runs/exports/sprint_sku1 --video runs/eval_sprint/run.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

# the renderer for --video: EGL on Linux (headless), the window system's elsewhere (Windows has no EGL backend, and
# the omni evaluation this module borrows from asks for EGL unless something is set)
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
import torch

SPEEDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
DT = 0.02
SETTLE_S = 2.0
LOOP_WZ_MAX = 0.4
TRACKED = 0.10          # top_tracked: the mean speed within this share of the command
VIDEO_SPEEDS = (0.3, 0.5, 0.7)
VIDEO_STAND_S, VIDEO_STOP_S = 1.0, 1.5


def summarise(speeds, per: int, vx, vy, wz, tilt, fell, lateral=None, along=None, dpsi=None) -> dict:
    """The ladder's table from per-robot means (tensors of len(speeds) * per, robot i on speeds[i % len(speeds)]).
    ``lateral``, ``along`` (m) and ``dpsi`` (rad), per robot at the end of its run: how far it ended off the line it
    started on, how far along that line, and how much its heading turned (the straightness columns)."""
    rows = []
    m = len(speeds)
    for j, v in enumerate(speeds):
        idx = torch.arange(j, m * per, m)
        up = ~fell[idx]
        mean = float(vx[idx][up].mean()) if bool(up.any()) else 0.0
        straight = {}
        if lateral is not None and bool(up.any()):
            lat, alg = lateral[idx][up].abs(), along[idx][up].clamp(min=1e-3)
            straight = {"off_line_m": round(float(lat.mean()), 3), "off_line_max_m": round(float(lat.max()), 3),
                        "off_line_per_m": round(float((lat / alg).mean()), 3),
                        "heading_deg": round(math.degrees(float(dpsi[idx][up].abs().mean())), 1),
                        "heading_max_deg": round(math.degrees(float(dpsi[idx][up].abs().max())), 1)}
        rows.append({"command": float(v), "speed": round(mean, 4), "ratio": round(mean / v, 3) if v else 0.0,
                     "speed_std": round(float(vx[idx][up].std()), 4) if int(up.sum()) > 1 else 0.0,
                     "sideways": round(float(vy[idx][up].abs().mean()), 4) if bool(up.any()) else 0.0,
                     "yaw_rate": round(float(wz[idx][up].mean()), 4) if bool(up.any()) else 0.0,
                     "tilt_max_deg": round(math.degrees(float(tilt[idx].max())), 1),
                     "falls": int(fell[idx].sum()), "robots": per, **straight})
    clean = [r for r in rows if r["falls"] == 0]
    tracked = [r for r in clean if abs(r["ratio"] - 1.0) <= TRACKED]
    return {"rows": rows, "top_speed": max((r["speed"] for r in clean), default=0.0),
            "top_tracked": max((r["command"] for r in tracked), default=0.0)}


def table(res: dict) -> str:
    out = ["command  speed   ratio  spread  sideways  yaw     tilt   falls  off line        heading",
           "m/s      m/s            m/s     m/s       rad/s   deg           mean/max m     mean/max deg"]
    for r in res["rows"]:
        line = (f"{r['command']:<8.2f} {r['speed']:<7.3f} {r['ratio']:<6.2f} {r['speed_std']:<7.3f} "
                f"{r['sideways']:<9.3f} {r['yaw_rate']:<+7.2f} {r['tilt_max_deg']:<6.1f} {r['falls']}/{r['robots']:<4}")
        if "off_line_m" in r:
            line += (f" {r['off_line_m']:.3f}/{r['off_line_max_m']:.3f}    "
                     f"{r['heading_deg']:.1f}/{r['heading_max_deg']:.1f}")
        out.append(line)
    out.append(f"top speed without a fall {res['top_speed']:.3f} m/s; fastest command tracked within "
               f"{TRACKED:.0%}: {res['top_tracked']:.2f} m/s")
    return "\n".join(out)


def make_env(args, n: int, episode_s: float, reach: float, camera: tuple | None = None, body_load: bool = False):
    """The policy and its plant on one flat tile with ``n`` robots; ``camera`` (distance, elevation, azimuth): with
    the robot's meshes and a renderer, the camera following the base; ``body_load``: a contact sensor on every body
    (``run_metrics.add_body_load_sensor``)."""
    from mjlab.envs import ManagerBasedRlEnv

    from mp4_rl.common.env import TerrainOptions, make_terrain_env_cfg
    from mp4_rl.skills.walker.eval import omni
    from mp4_rl.skills.walker.eval import terrain as te
    pol = te.TorchPolicy(Path(args.policy) / "policy.npz", args.device)
    kw = omni.env_kwargs(pol, n, "flat", render=camera is not None, tilt_limit=args.tilt_limit)
    kw.update(tile=float(args.tile), rows=1, episode_s=episode_s)
    if args.friction:
        kw["friction_range"] = tuple(args.friction)
    if reach > args.tile / 2 - 0.5:
        raise SystemExit(f"--tile {args.tile}: the fastest robot would leave it ({reach:.1f} m from the centre)")
    cfg = make_terrain_env_cfg(TerrainOptions(**kw))
    cfg.seed = args.seed
    if body_load:
        from mp4_rl.skills.walker.eval.run_metrics import add_body_load_sensor
        add_body_load_sensor(cfg)
    if camera is not None:
        cfg.viewer.width, cfg.viewer.height = 960, 540
        cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = camera
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if camera is not None else None)
    return pol, env, kw


RULER_PX_PER_M = 640        # the video's ruler: a schematic scale (the floor is plain, so it shows the distance run)


def caption(frame, text: str, distance: float | None = None):
    """``frame`` (H, W, 3 uint8) with a line of text along its top and, with ``distance`` (m run so far), a ruler
    along its bottom that slides under a fixed mark: a tick every 0.1 m, a label every 0.5 m."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(np.asarray(frame))
    try:
        font, small = ImageFont.load_default(size=26), ImageFont.load_default(size=18)
    except TypeError:                   # an older Pillow: its small default font
        font = small = ImageFont.load_default()
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle((0, 0, w, 44), fill=(0, 0, 0))
    d.text((14, 8), text, fill=(255, 255, 255), font=font)
    if distance is not None:
        d.rectangle((0, h - 50, w, h), fill=(0, 0, 0))
        half = w / 2 / RULER_PX_PER_M
        for i in range(int((distance - half) * 10) - 1, int((distance + half) * 10) + 2):
            x = w / 2 + (i / 10 - distance) * RULER_PX_PER_M
            major = i % 5 == 0
            d.line((x, h - 50, x, h - (26 if major else 38)), fill=(255, 255, 255), width=2 if major else 1)
            if major:
                d.text((x + 4, h - 26), f"{i / 10:.1f} m", fill=(255, 255, 255), font=small)
        d.polygon(((w / 2 - 8, h - 64), (w / 2 + 8, h - 64), (w / 2, h - 50)), fill=(255, 210, 0))
    return np.asarray(im)


@torch.no_grad()
def run_video(args) -> dict:
    import imageio

    from mp4_rl.common.heading import pi_step
    from mp4_rl.skills.walker.eval import omni
    from mp4_rl.skills.walker.eval import terrain as te
    speeds = tuple(float(v) for v in args.speeds)
    seg = float(args.video_seconds)
    plan = [(0.0, VIDEO_STAND_S)] + [(v, seg) for v in speeds] + [(0.0, VIDEO_STOP_S)]
    total = sum(t for _, t in plan)
    pol, env, _ = make_env(args, 1, total + 1.0, sum(v * t for v, t in plan), camera=tuple(args.camera))
    C = torch.zeros(1, 3, device=env.device)
    cmd = omni.pin_commands(env, C)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    psi0 = te.yaw_of(robot.data.root_link_quat_w).clone()
    integ = torch.zeros(1, device=env.device)
    frames, fell, reached = [], False, []
    start = robot.data.root_link_pos_w[0, :2].clone()
    for v, t in plan:
        acc = []
        for k in range(int(round(t / DT))):
            wz = torch.zeros(1, device=env.device)
            if args.heading_loop and v > 0:
                err = te.wrap(psi0 - te.yaw_of(robot.data.root_link_quat_w))
                wz, integ = pi_step(err, integ, DT, wz_max=LOOP_WZ_MAX)
            C[0, 0], C[0, 2] = v, float(wz[0])
            cmd.vel_command_b[:] = C
            obs, _, term, _, _ = env.step(pol(obs["actor"]))
            fell = fell or bool(term[0])
            vx = float(robot.data.root_link_lin_vel_b[0, 0])
            if (k + 1) * DT > min(1.0, t / 2):
                acc.append(vx)
            run = float((robot.data.root_link_pos_w[0, :2] - start).norm())
            frames.append(caption(env.render(), f"command {v:.2f} m/s    speed {vx:.2f} m/s", distance=run))
        if v > 0:
            reached.append({"command": v, "speed": round(sum(acc) / max(len(acc), 1), 3)})
    env.close()
    Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.video, frames, fps=int(round(1 / DT)))
    return {"video": str(args.video), "seconds_each": seg, "rows": reached, "fell": fell, "policy": str(args.policy)}


@torch.no_grad()
def evaluate(args) -> dict:
    from mp4_rl.common.env import TerrainOptions
    from mp4_rl.common.heading import pi_step
    from mp4_rl.skills.walker.eval import omni
    from mp4_rl.skills.walker.eval import terrain as te
    speeds = tuple(float(v) for v in args.speeds)
    n = len(speeds) * args.per
    pol, env, kw = make_env(args, n, args.seconds + 1.0, max(speeds) * args.seconds)
    dev = env.device
    C = torch.tensor([(speeds[i % len(speeds)], 0.0, 0.0) for i in range(n)], dtype=torch.float32, device=dev)
    cmd = omni.pin_commands(env, C)
    obs, _ = env.reset()
    robot = env.scene["robot"]
    psi0 = te.yaw_of(robot.data.root_link_quat_w).clone()
    p0 = robot.data.root_link_pos_w[:, :2].clone()
    end = p0.clone()
    psi_end = psi0.clone()
    integ = torch.zeros(n, device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    acc = torch.zeros(3, n, device=dev)
    count = torch.zeros(n, device=dev)
    tilt = torch.zeros(n, device=dev)
    for k in range(int(round(args.seconds / DT))):
        if args.heading_loop:
            err = te.wrap(psi0 - te.yaw_of(robot.data.root_link_quat_w))
            wz, integ = pi_step(err, integ, DT, wz_max=LOOP_WZ_MAX)
            C[:, 2] = wz
            cmd.vel_command_b[:, 2] = wz
        obs, _, term, _, _ = env.step(pol(obs["actor"]))
        fell |= term
        live = ~fell
        end = torch.where(live[:, None], robot.data.root_link_pos_w[:, :2], end)
        psi_end = torch.where(live, te.yaw_of(robot.data.root_link_quat_w), psi_end)
        g = robot.data.projected_gravity_b
        tilt = torch.where(live, torch.maximum(tilt, torch.acos((-g[:, 2]).clamp(-1.0, 1.0))), tilt)
        if (k + 1) * DT > SETTLE_S:
            v, w = robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b
            acc += torch.stack((v[:, 0], v[:, 1], w[:, 2])) * live
            count += live
    acc = acc / count.clamp(min=1.0)
    d = end - p0                                  # in the start frame: along the start heading, and left of it
    c, s_ = torch.cos(psi0), torch.sin(psi0)
    along, lateral = d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c
    dpsi = te.wrap(psi_end - psi0)
    res = summarise(speeds, args.per, acc[0].cpu(), acc[1].cpu(), acc[2].cpu(), tilt.cpu(), fell.cpu(),
                    lateral.cpu(), along.cpu(), dpsi.cpu())
    res.update(policy=str(args.policy), seed=args.seed, seconds=args.seconds, settle_s=SETTLE_S, tile=args.tile,
               friction_range=list(kw.get("friction_range", TerrainOptions.friction_range)),
               heading_loop=bool(args.heading_loop), action_scale=list(pol.scale), robot=pol.meta.get("robot", "sku2"))
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="an exported policy folder (policy.npz)")
    ap.add_argument("--speeds", type=float, nargs="+", metavar="M_S",
                    help="default 0.2 to 1.4 in steps of 0.1 (--video: 0.3 0.5 0.7)")
    ap.add_argument("--per", type=int, default=16, help="robots per speed")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--tile", type=float, default=40.0, help="the flat tile's side (m)")
    ap.add_argument("--friction", type=float, nargs=2, metavar=("LO", "HI"), help="the feet's friction range")
    ap.add_argument("--heading-loop", action="store_true", help="the robot's PI heading loop holds the start heading")
    ap.add_argument("--tilt-limit", type=float, default=1.0, help="rad: the tilt that ends a trial as a fall")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--json")
    ap.add_argument("--video", metavar="FILE.mp4", help="instead of the ladder: a video of one robot running --speeds")
    ap.add_argument("--video-seconds", type=float, default=3.0, help="--video: seconds per speed")
    ap.add_argument("--camera", type=float, nargs=3, default=(0.6, -12.0, 90.0), metavar=("DIST", "ELEV", "AZIM"),
                    help="--video: the camera following the robot")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.speeds is None:
        args.speeds = list(VIDEO_SPEEDS if args.video else SPEEDS)
    if min(args.speeds) <= 0 or args.per < 1 or args.seconds <= SETTLE_S or args.video_seconds <= 0:
        raise SystemExit(f"--speeds > 0, --per >= 1, --seconds > {SETTLE_S}, --video-seconds > 0")
    if args.video:
        res = run_video(args)
        for r in res["rows"]:
            print(f"command {r['command']:.2f} m/s: {r['speed']:.3f} m/s", flush=True)
        print(f"VIDEO {res['video']}" + (" (the robot fell)" if res["fell"] else ""), flush=True)
    else:
        res = evaluate(args)
        print(table(res), flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
