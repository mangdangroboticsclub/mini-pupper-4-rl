"""Export a policy for the robot: the actor's mean net as numpy arrays, with what the runner needs to use it.

``export(checkpoint, out)`` writes ``out/policy.npz``: the layers (``W0, b0, ...``, ELU between them), the action
scale, the contract's hash, the observation layout (``meta``: ``history``, ``omni``, ``obs_terms_extra``), the policy's
kind and action band (``kind``: "walk" or "getup"; ``band_deg``: 12 floats about the stand, the runner's decoder band), the
joint limits (``limits``: trained / evaluated with the measured limits; ``bounds``: the decoder's clamps,
``policy.Bounds.to_meta()``, or None; ``stand_offset_abd_deg``: the abductions' stand offset, deg outward), the
target filter (``action_filter_alpha``: the decoder's low-pass alpha, 0 without one, ``policy.policy_filter_alpha``),
the clock a gait schedule adds to the observation (``obs_terms_extra``: ``clock:<Hz>``, ``policy.policy_clock_hz``),
and fixtures (observations and the torch actions for them), so that the robot side can check its numpy forward pass
(``NumpyPolicy``, numpy only) against training (``fixture_tolerance``). An actor with an observation normaliser (``obs_norm``) has it folded
into ``W0, b0`` (meta ``obs_normalizer``), so the runner needs nothing extra; the fixtures come from the torch actor with its
normaliser. Metas name checkpoints and source policies by hash only, never by path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mp4_rl.common.policy import (
    CONTRACT_JSON,
    POLICY_KINDS,
    Bounds,
    band_deg_array,
    clock_term,
    obs_size,
    policy_filter_alpha,
)


def fixture_tolerance(act) -> float:
    """How far the numpy forward pass may be from the torch outputs ``act``: float32 rounding grows with the outputs' size."""
    return 1e-5 * max(1.0, float(np.abs(act).max()))


class NumpyPolicy:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_layers"]))]
        self.scale = d["scale"]
        self.meta = json.loads(str(d["meta"]))

    def __call__(self, obs) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))).astype(np.float32)     # ELU
        return x


def stacked_index(term: str, hist: int, j: int = 0, heading: bool = False, clock: bool = False) -> int:
    """The index of float ``j`` of term ``term``'s newest frame in a history-stacked observation (``HistoryStacker``:
    each term's frames oldest to newest, the terms in order)."""
    from mp4_rl.common.policy import obs_terms
    n = 0
    for name, sl in obs_terms(heading, clock):
        w = sl.stop - sl.start
        if name == term:
            return n + (hist - 1) * w + j
        n += w * hist
    raise KeyError(term)


def merge_stride(arrays: dict, stride_sd: dict, k, scale, history: int) -> dict:
    """One network computing ``policy * k + stride / scale`` (the training's servo action before its clamp): the
    policy's layers ``arrays`` (W0, b0, ...) and a ``StrideNet``'s state dict of the same depth, block-diagonal; the
    stride's first layer reads the newest frame's clock (sin, cos) and forward command from the stacked observation."""
    n = len([key for key in arrays if key.startswith("W")])
    if len([key for key in stride_sd if key.endswith(".weight")]) != n:
        raise ValueError("the stride network's depth must match the policy's")
    sw = [stride_sd[f"mlp.{2 * i}.weight"].numpy().astype(np.float32) for i in range(n)]
    sb = [stride_sd[f"mlp.{2 * i}.bias"].numpy().astype(np.float32) for i in range(n)]
    hist = max(int(history), 1)
    cols = [stacked_index("clock", hist, 0, clock=True), stacked_index("clock", hist, 1, clock=True),
            stacked_index("command", hist, 0, clock=True)]
    k = np.asarray(k, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32) * np.ones(12, dtype=np.float32)
    out = {}
    for i in range(n):
        w, b = arrays[f"W{i}"], arrays[f"b{i}"]
        if i == 0:
            s0 = np.zeros((sw[0].shape[0], w.shape[1]), dtype=np.float32)
            s0[:, cols] = sw[0]
            m, mb = np.concatenate([w, s0]), np.concatenate([b, sb[0]])
        elif i < n - 1:
            m = np.zeros((w.shape[0] + sw[i].shape[0], w.shape[1] + sw[i].shape[1]), dtype=np.float32)
            m[:w.shape[0], :w.shape[1]], m[w.shape[0]:, w.shape[1]:] = w, sw[i]
            mb = np.concatenate([b, sb[i]])
        else:
            m = np.concatenate([w * k[:, None], sw[i] / scale[:, None]], axis=1)
            mb = b * k + sb[i] / scale
        out[f"W{i}"], out[f"b{i}"] = m.astype(np.float32), mb.astype(np.float32)
    return out


def export(checkpoint, out_dir, scale, fixtures: int = 256, seed: int = 0, omni: bool = True,
           history: int = 0, band_deg=None, kind: str = "walk", getup_phase_s: float = 0.0, bounds: dict | None = None,
           stand_offset_abd_deg: float = 0.0, action_filter_alpha: float = 0.0, actuator: str = "md300",
           legs: dict | None = None, contract_json=None, leg_leg_contacts: bool = False,
           display_collision: bool = False, clock_hz: float | None = None, stride=None,
           residual_k=None) -> Path:
    """``omni``: the policy observes the whole command (vx, vy, wz); the runner refuses vy / wz for one that does
    not. ``band_deg``: the band the policy was trained with (``policy.band_deg_array``; default the walking band);
    ``kind``: "walk" or "getup". ``getup_phase_s`` > 0 (a phased get-up): meta ``getup_phase_s``; the command's three
    floats then carry (phi, sin 2 pi phi, cos 2 pi phi), phi = the time since the get-up began / getup_phase_s, held at 1
    (the runner feeds it from its GETUP entry). ``bounds``: the decoder's clamps (``bounds.decoder_bounds(kind).to_meta()``; meta ``limits``
    true); ``stand_offset_abd_deg``: the abduction stand offset (deg outward); ``action_filter_alpha``: the target
    filter the policy was trained with (its final alpha; 0: none); ``actuator``: the servo model it was trained on
    (``servo_model.ACTUATORS``; meta ``actuator``, which the evaluators take as their default). ``legs``: the legs the
    policy was trained on (``mp4_sim.robot.model.legs_meta``), meta ``legs``; None: no key. ``contract_json``: the
    calibration the policy is exported for (meta ``contract_sha256``; None: the SKU2's in ``mp4_sim``). Meta ``robot``:
    the legs' ``robot`` when it is not SKU2 (no key: SKU2). Meta ``leg_leg_contacts`` / ``display_collision`` (only when
    on): the run's contact options, which the evaluators take as their default. ``clock_hz``: the clock input the policy
    was trained with (a gait schedule's ``clock_hz``): meta ``obs_terms_extra`` ``["clock:<Hz>"]``, two floats after the
    45, their own block in a history (``policy.PolicyInput``); None: no key. ``stride``: a ``StrideNet`` file fed forward
    under the policy in training (``walker.schedule.attach_stride``), merged into the network with the policy's output
    scaled by ``residual_k`` (12 floats; ``merge_stride``), so the file's network is the training's action before the
    clamp; meta ``stride``."""
    if kind not in POLICY_KINDS:
        raise ValueError(f"kind {kind!r}: one of {POLICY_KINDS}")
    band = band_deg_array(band_deg)
    Bounds.from_meta(bounds)                             # validated (None passes)
    extra_terms = [clock_term(clock_hz)] if clock_hz is not None else []      # validated
    alpha = policy_filter_alpha({"action_filter_alpha": action_filter_alpha})     # validated
    import torch

    from mp4_rl.common.actor import load_actor
    from mp4_rl.paths import sha256
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    lin = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    arrays = {}
    for i, idx in enumerate(lin):
        arrays[f"W{i}"] = sd[f"mlp.{idx}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"mlp.{idx}.bias"].numpy().astype(np.float32)
    from mp4_rl.common import obs_norm
    norm = obs_norm.read(sd)          # an observation normaliser: folded into the first layer (the format unchanged)
    if norm is not None:
        arrays["W0"], arrays["b0"] = obs_norm.fold(arrays["W0"], arrays["b0"], norm[0].numpy(), norm[1].numpy())
    actor = load_actor(checkpoint, device="cpu")          # the torch reference, the normaliser included
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 0.5, (fixtures, arrays["W0"].shape[1])).astype(np.float32)
    assert arrays["W0"].shape[1] == obs_size(clock=clock_hz is not None) * max(history, 1), arrays["W0"].shape
    with torch.no_grad():
        act = actor(torch.from_numpy(obs)).numpy()
    stride_meta = None
    if stride is not None:
        if clock_hz is None:
            raise ValueError("a stride fed forward needs the clock")
        from mp4_rl.skills.walker.schedule import StrideNet
        net = StrideNet.load(stride, "cpu")
        k = np.ones(12, dtype=np.float32) if residual_k is None else np.asarray(residual_k, dtype=np.float32)
        h = max(history, 1)
        x = obs[:, [stacked_index("clock", h, 0, clock=True), stacked_index("clock", h, 1, clock=True),
                    stacked_index("command", h, 0, clock=True)]]
        with torch.no_grad():
            ff = net.mlp(torch.from_numpy(x)).numpy()
        act = act * k + ff / (np.asarray(scale, dtype=np.float32) * np.ones(12, dtype=np.float32))
        arrays = merge_stride(arrays, net.state_dict(), k, scale, history)
        stride_meta = {"sha256": hashlib.sha256(Path(stride).read_bytes()).hexdigest(), "hidden": list(net.hidden),
                       "residual_k": [float(v) for v in k]}
    meta = {"checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "contract_sha256": sha256(CONTRACT_JSON if contract_json is None else contract_json),
            "obs": "ang_vel 3, gravity 3, command 3, pos 12, vel 12, prev_action 12 (contract.py)"
                   + (", clock 2 (sin, cos 2 pi f t)" if extra_terms else ""),
            "activation": "elu", "omni": bool(omni), "history": int(history),
            "kind": kind, "band_deg": [float(v) for v in band], "limits": bounds is not None, "bounds": bounds,
            "stand_offset_abd_deg": float(stand_offset_abd_deg), "action_filter_alpha": alpha,
            "actuator": str(actuator),
            "hidden": [int(arrays[f"W{i}"].shape[0]) for i in range(len(lin) - 1)]}
    if stride_meta is not None:
        meta["stride"] = stride_meta
    if norm is not None:
        meta["obs_normalizer"] = {"folded": True, "eps": obs_norm.EPS}
    if legs is not None:
        meta["legs"] = dict(legs)
        if legs.get("robot") not in (None, "sku2"):            # the robot it was trained on (mp4_sim.robots)
            meta["robot"] = str(legs["robot"])
    if leg_leg_contacts:
        meta["leg_leg_contacts"] = True
    if display_collision:
        meta["display_collision"] = True
    if extra_terms:
        meta["obs_terms_extra"] = extra_terms
    if getup_phase_s:
        if kind != "getup":
            raise ValueError("getup_phase_s needs kind 'getup'")
        meta["getup_phase_s"] = float(getup_phase_s)
    path = out / "policy.npz"
    np.savez(path, n_layers=len(lin), scale=np.asarray(scale, dtype=np.float32), meta=json.dumps(meta),
             fixture_obs=obs, fixture_act=act, **arrays)
    p = NumpyPolicy(path)
    err = float(np.abs(p(obs) - act).max())
    assert err < fixture_tolerance(act), err
    return path


def with_meta(src_dir, out_dir, **updates) -> Path:
    """A copy of an exported policy (``src_dir/policy.npz``, the same arrays) with meta keys replaced (e.g. ``bounds``,
    ``limits``, ``stand_offset_abd_deg``: a stand change without retraining); the source's hash is recorded as
    ``source_policy_sha256``."""
    from mp4_rl.paths import sha256
    src = Path(src_dir) / "policy.npz"
    d = dict(np.load(src, allow_pickle=False))
    meta = json.loads(str(d.pop("meta")))
    if "bounds" in updates:
        Bounds.from_meta(updates["bounds"])
    if "action_filter_alpha" in updates:
        updates = {**updates, "action_filter_alpha": policy_filter_alpha(updates)}
    meta.update(updates)
    meta["source_policy_sha256"] = sha256(src)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "policy.npz"
    np.savez(path, meta=json.dumps(meta), **d)
    p = NumpyPolicy(path)
    assert float(np.abs(p(d["fixture_obs"]) - d["fixture_act"]).max()) < fixture_tolerance(d["fixture_act"])
    return path
