#!/usr/bin/env python
"""Give a training checkpoint another action scale without changing what its policy does.

    python -m mp4_rl.common.rescale mp4_rl/skills/walker/checkpoints/sku1/walker/model_11792.pt runs/sprint_sku1/start \\
        --action-scale 0.25 1.0 1.0

A policy's action ``a`` in [-1, 1] moves a servo ``scale * a`` rad from the stand (``common/policy.py``), so the scale
bounds how far a leg can reach: the walker's 0.5 rad on hip and knee gives a stride of at most 60 mm at the stand's
height, 1.0 rad (inside the walking band's 60 deg) 116 mm. A trainer keeps its parent's scale (the network's outputs and
its previous-action inputs are in action units), so a wider one needs a parent in that scale. This tool writes one:

- the actor's last layer times k = old / new per servo, and its previous-action input columns (every history frame)
  divided by k: the same observation gives the same servo targets;
- the exploration noise (``distribution.std_param``) times k: the same noise in radians;
- the critic's previous-action input columns divided by k: the same values;
- Adam's moments of those parameters rescaled to match (a parameter times d has gradients divided by d);
- ``config.json`` with the new ``action_scale`` and a ``rescaled`` record (the source's name and sha256, both scales).

The result is checked on random observations before it is written (targets within 1e-5 rad, values within 1e-4).
Where the old policy clipped an action at +-1 (0.5 rad), the new one clips later, so its targets can go further:
that is the point. ``AnchorPPO`` rescales a policy-folder anchor to the run's scale itself (``walker/train.py``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mp4_rl.common.policy import BAND_DEG
from mp4_rl.paths import sha256

OBS = 45                            # one frame of the actor's observation (common/policy.py)
PREV_ACTION = (33, 45)              # the previous action in it, and in the critic's first 45 inputs
CLOCK = 2                           # a gait schedule's clock (sin, cos), stacked after the previous action


def scale12(values) -> np.ndarray:
    """An action scale as 12 values (servo order): three (abduction, hip, knee) for every leg, or twelve."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 3:
        v = np.tile(v, 4)
    if v.shape != (12,) or not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError(f"action scale: 3 or 12 positive values, not {values!r}")
    return v


def _last_layer(sd: dict) -> int:
    return max(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))


def factors(ck: dict, k: np.ndarray, frames: int) -> tuple[dict, dict]:
    """Per parameter of the actor and of the critic, the factor its tensor is multiplied by (same shape; parameters
    not named are unchanged)."""
    import torch
    actor, critic = ck["actor_state_dict"], ck["critic_state_dict"]
    for name, sd in (("actor", actor), ("critic", critic)):
        if any(key.startswith("obs_normalizer.") for key in sd):
            raise ValueError(f"the {name} has an observation normaliser: not supported")
    kt = torch.tensor(k, dtype=torch.float64)
    w0 = actor["mlp.0.weight"]
    if w0.shape[1] not in (OBS * frames, (OBS + CLOCK) * frames):
        raise ValueError(f"the actor reads {w0.shape[1]} inputs, not {frames} frames of {OBS} (or {OBS + CLOCK} with a clock)")
    fa = {}
    col = torch.ones(w0.shape[1], dtype=torch.float64)
    if frames == 1:
        col[PREV_ACTION[0]:PREV_ACTION[1]] = 1.0 / kt
    else:           # stacked: each term's frames oldest to newest; the previous action is the last term
        col[PREV_ACTION[0] * frames:PREV_ACTION[1] * frames] = (1.0 / kt).repeat(frames)   # a clock after it stays
    fa["mlp.0.weight"] = col[None, :].expand_as(w0)
    n = _last_layer(actor)
    if actor[f"mlp.{n}.weight"].shape[0] != 12:
        raise ValueError("the actor's last layer does not have 12 outputs")
    fa[f"mlp.{n}.weight"] = kt[:, None].expand_as(actor[f"mlp.{n}.weight"])
    fa[f"mlp.{n}.bias"] = kt
    if "distribution.std_param" in actor:
        if actor["distribution.std_param"].shape != (12,):
            raise ValueError("the exploration noise is not one value per servo")
        fa["distribution.std_param"] = kt
    elif any(key.startswith("distribution.") for key in actor):
        raise ValueError("the exploration noise is not a plain standard deviation (std_type 'scalar')")
    c0 = critic["mlp.0.weight"]
    if c0.shape[1] < PREV_ACTION[1]:
        raise ValueError("the critic reads fewer inputs than one observation frame")
    ccol = torch.ones(c0.shape[1], dtype=torch.float64)
    ccol[PREV_ACTION[0]:PREV_ACTION[1]] = 1.0 / kt
    fc = {"mlp.0.weight": ccol[None, :].expand_as(c0)}
    return fa, fc


def rescale_checkpoint(ck: dict, old, new, frames: int) -> tuple[dict, str]:
    """``ck`` (a loaded checkpoint) in the action scale ``new`` instead of ``old``; and what was done with the
    optimizer's state ("rescaled", or why it was left as it was)."""
    old, new = scale12(old), scale12(new)
    k = old / new
    fa, fc = factors(ck, k, frames)
    out = dict(ck)
    out["actor_state_dict"] = {key: (v.double() * fa[key]).to(v.dtype) if key in fa else v.clone()
                               for key, v in ck["actor_state_dict"].items()}
    out["critic_state_dict"] = {key: (v.double() * fc[key]).to(v.dtype) if key in fc else v.clone()
                                for key, v in ck["critic_state_dict"].items()}
    # Adam's state: one entry per parameter in the optimizer's order. A parameter times d has gradients divided by d.
    opt = ck.get("optimizer_state_dict")
    note = "no optimizer state"
    if isinstance(opt, dict) and opt.get("state"):
        state = opt["state"]
        keys = sorted(state)
        shapes = [tuple(state[i]["exp_avg"].shape) if "exp_avg" in state[i] else None for i in keys]
        orders = {"critic, actor": [("c", n, v) for n, v in ck["critic_state_dict"].items()]
                  + [("a", n, v) for n, v in ck["actor_state_dict"].items()],
                  "actor, critic": [("a", n, v) for n, v in ck["actor_state_dict"].items()]
                  + [("c", n, v) for n, v in ck["critic_state_dict"].items()]}
        match = [o for o in orders.values() if [tuple(v.shape) for _, _, v in o] == shapes]
        if len(match) != 1:
            note = "optimizer state left as it was (its parameters' order was not recognised)"
        else:
            new_state = {}
            for i, (which, name, _) in zip(keys, match[0]):
                f = (fa if which == "a" else fc).get(name)
                e = dict(state[i])
                if f is not None:
                    e["exp_avg"] = (e["exp_avg"].double() / f).to(e["exp_avg"].dtype)
                    e["exp_avg_sq"] = (e["exp_avg_sq"].double() / (f * f)).to(e["exp_avg_sq"].dtype)
                new_state[i] = e
            out["optimizer_state_dict"] = {**opt, "state": new_state}
            note = "rescaled"
    return out, note


def _mlp(sd: dict, x):
    import torch
    n = _last_layer(sd)
    for i in range(0, n + 1, 2):
        x = x @ sd[f"mlp.{i}.weight"].double().T + sd[f"mlp.{i}.bias"].double()
        if i < n:
            x = torch.nn.functional.elu(x)
    return x


def check(ck: dict, out: dict, old, new, frames: int, samples: int = 256, seed: int = 0) -> dict:
    """The largest differences between the two checkpoints on random observations: the servo targets (rad, before any
    clipping) and the critic's values."""
    import torch
    old, new = scale12(old), scale12(new)
    k = torch.tensor(old / new)
    g = torch.Generator().manual_seed(seed)
    wa = ck["actor_state_dict"]["mlp.0.weight"].shape[1]
    wc = ck["critic_state_dict"]["mlp.0.weight"].shape[1]
    xa = torch.randn(samples, wa, generator=g, dtype=torch.float64)
    xc = torch.randn(samples, wc, generator=g, dtype=torch.float64)
    xa2, xc2 = xa.clone(), xc.clone()
    if frames == 1:
        xa2[:, PREV_ACTION[0]:PREV_ACTION[1]] *= k
    else:
        xa2[:, PREV_ACTION[0] * frames:PREV_ACTION[1] * frames] *= k.repeat(frames)
    xc2[:, PREV_ACTION[0]:PREV_ACTION[1]] *= k
    t0 = _mlp(ck["actor_state_dict"], xa) * torch.tensor(old)
    t1 = _mlp(out["actor_state_dict"], xa2) * torch.tensor(new)
    v0, v1 = _mlp(ck["critic_state_dict"], xc), _mlp(out["critic_state_dict"], xc2)
    return {"target_rad": float((t0 - t1).abs().max()), "value": float((v0 - v1).abs().max())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="a checkpoint, model_<k>.pt, with its run's config.json beside it")
    ap.add_argument("out", help="the folder to write model_<k>.pt and config.json into")
    ap.add_argument("--action-scale", type=float, nargs="+", required=True, metavar="RAD",
                    help="the new scale: abduction, hip and knee (for every leg), or twelve values in servo order")
    a = ap.parse_args(argv)
    import torch
    src = Path(a.ckpt)
    cfg = json.loads((src.parent / "config.json").read_text())
    opts = cfg["task"]["options"]
    old = scale12(opts["action_scale"])
    try:
        new = scale12(a.action_scale)
    except ValueError as e:
        raise SystemExit(str(e))
    frames = max(int(opts.get("history", 0) or 0), 1)
    over = np.degrees(new) > BAND_DEG + 1e-9
    if np.any(over):
        print(f"NOTE the scale exceeds the walking band ({BAND_DEG[:3].tolist()} deg) on {int(over.sum())} servos: "
              "actions beyond it are clamped", flush=True)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    try:
        out, note = rescale_checkpoint(ck, old, new, frames)
    except ValueError as e:
        raise SystemExit(f"{src}: {e}")
    diff = check(ck, out, old, new, frames)
    if diff["target_rad"] > 1e-5 or diff["value"] > 1e-4:
        raise SystemExit(f"the rescaled checkpoint differs from its source: {diff}")
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst / src.name)
    cfg["task"]["options"] = {**opts, "action_scale": [round(float(x), 6) for x in new]}
    cfg["rescaled"] = {"from": src.name, "from_sha256": sha256(src), "old_action_scale": [float(x) for x in old],
                       "new_action_scale": [round(float(x), 6) for x in new], "optimizer": note, "check": diff}
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"RESCALED {dst / src.name}: action scale {old[:3].tolist()} -> {new[:3].tolist()} rad, optimizer {note}, "
          f"largest target difference {diff['target_rad']:.2e} rad", flush=True)


if __name__ == "__main__":
    main()
