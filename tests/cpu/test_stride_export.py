"""A stride fed forward under the policy, merged into one network for the robot (``policy_file.merge_stride``).

``MP4_STRIDE_CHECKPOINT`` (a checkpoint trained with ``--residual-stride``, its run's ``config.json`` beside it): the
exported network against the servo action's own sum (policy x scale + stride) in the run's environment, step by step.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mp4_rl.common.policy import obs_size
from mp4_rl.common.policy_file import NumpyPolicy, merge_stride, stacked_index
from mp4_rl.skills.walker.schedule import StrideNet, residual_k

HIST = 10


def _policy_arrays(rng, widths):
    dims = (obs_size(clock=True) * HIST,) + tuple(widths) + (12,)
    out = {}
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        out[f"W{i}"] = rng.normal(0, 1 / np.sqrt(a), (b, a)).astype(np.float32)
        out[f"b{i}"] = rng.normal(0, 0.1, b).astype(np.float32)
    return out


def _forward(arrays, x):
    n = len([k for k in arrays if k.startswith("W")])
    for i in range(n):
        x = x @ arrays[f"W{i}"].T + arrays[f"b{i}"]
        if i < n - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    return x


def test_the_merged_network_is_the_policy_scaled_plus_the_stride():
    rng = np.random.default_rng(0)
    pol = _policy_arrays(rng, (128, 128, 64))
    torch.manual_seed(0)
    net = StrideNet((32, 32, 32))
    k = residual_k(0.35, 0.5).numpy()
    scale = np.linspace(0.3, 0.9, 12).astype(np.float32)
    obs = rng.normal(0, 0.5, (64, obs_size(clock=True) * HIST)).astype(np.float32)
    feats = obs[:, [stacked_index("clock", HIST, 0, clock=True), stacked_index("clock", HIST, 1, clock=True),
                    stacked_index("command", HIST, 0, clock=True)]]
    with torch.no_grad():
        ff = net.mlp(torch.from_numpy(feats)).numpy()
    want = _forward(pol, obs) * k + ff / scale
    merged = merge_stride(pol, net.state_dict(), k, scale, HIST)
    assert np.abs(_forward(merged, obs) - want).max() < 1e-4
    assert merged["W0"].shape == (160, obs.shape[1]) and merged["W2"].shape == (96, 160)
    # not vacuous: without the stride's block the output differs
    cut = dict(merged)
    cut["W3"] = merged["W3"].copy()
    cut["W3"][:, 64:] = 0.0
    assert np.abs(_forward(cut, obs) - want).max() > 1e-2


def test_the_newest_frames_clock_and_command_are_where_the_stacker_puts_them():
    from mp4_rl.common.policy import HistoryStacker
    st = HistoryStacker(HIST, clock=True)
    base = np.zeros(obs_size(clock=True), dtype=np.float32)
    for t in range(HIST):
        o = base.copy()
        o[6], o[45], o[46] = 100 + t, 200 + t, 300 + t          # command vx, clock sin, clock cos
        x = st(o)
    assert x[stacked_index("command", HIST, 0, clock=True)] == 100 + HIST - 1
    assert x[stacked_index("clock", HIST, 0, clock=True)] == 200 + HIST - 1
    assert x[stacked_index("clock", HIST, 1, clock=True)] == 300 + HIST - 1


def test_a_stride_of_the_wrong_depth_is_refused():
    rng = np.random.default_rng(1)
    pol = _policy_arrays(rng, (128, 128, 64))
    with pytest.raises(ValueError):
        merge_stride(pol, StrideNet((32, 32)).state_dict(), np.ones(12), np.ones(12), HIST)


CHECKPOINT = os.environ.get("MP4_STRIDE_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="MP4_STRIDE_CHECKPOINT not set")
def test_a_trained_policy_with_its_stride_against_its_own_environment(tmp_path, monkeypatch):
    import sys

    from mp4_rl.common import export as export_cli
    from mp4_rl.common.actor import load_actor
    from mp4_rl.skills.walker.train import run_env
    from mjlab.envs import ManagerBasedRlEnv
    ck = Path(CHECKPOINT).resolve()
    monkeypatch.setattr(sys, "argv", ["export", str(ck), str(tmp_path / "pol")])
    export_cli.main()
    pol = NumpyPolicy(tmp_path / "pol" / "policy.npz")
    assert "stride" in pol.meta
    assert json.loads((tmp_path / "pol" / "config.json").read_text())["gait_schedule"]["residual_stride"] is None
    b, _ = run_env(ck, 4, "cpu", 3)
    cfg = b.env_cfg
    for key in list(cfg.events):
        if any(w in key for w in ("push", "kick", "topple")):
            cfg.events.pop(key)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    actor = load_actor(ck, device="cpu")
    obs, _ = env.reset()
    servo = env.action_manager.get_term("servo")
    worst, top = 0.0, 0.0
    with torch.no_grad():
        for _ in range(40):
            a = actor(obs["actor"])
            k = getattr(servo, "residual_scale", None)
            pre = (a if k is None else a * k) + servo.feedforward()       # the servo action's sum before its clamp
            got = pol(obs["actor"].numpy())
            worst = max(worst, float(np.abs(got - pre.numpy()).max()))
            top = max(top, float(pre.abs().max()))
            obs, *_ = env.step(a)
    env.close()
    assert worst < 1e-5 * max(1.0, top) * 10, (worst, top)
