"""A policy with a clock input (a gait schedule's, ``walker.schedule.obs_clock``): its export names the clock
(``clock:<Hz>``) after the 45, and the robot side (``policy.PolicyInput``, the runner's ``policy_act``) builds from the
same signals the observation the training environment gave the actor, the history included; the firmware's clock
(sin, cos of 2 pi f t from the policy's start) is the training clock at phase 0.

``MP4_CLOCK_CHECKPOINT`` (a training checkpoint, ``model_<k>.pt`` with its run's ``config.json``): the same check on
that run's own environment and actor, exported as ``common.export`` does."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from mp4_rl.common.policy import (
    CONTROL_DT,
    PolicyInput,
    assemble_observation,
    clock_obs,
    clock_term,
    obs_size,
    obs_terms,
    policy_clock_hz,
)
from mp4_rl.common.policy_file import NumpyPolicy, export, fixture_tolerance

SCALE = [0.25, 0.5, 0.5] * 4


def random_checkpoint(path: Path, inputs: int, hidden=(64, 32)) -> Path:
    import torch

    from mp4_rl.common.actor import mlp
    torch.manual_seed(0)
    sd = {f"mlp.{k}": v for k, v in mlp(inputs, 12, hidden).state_dict().items()}
    torch.save({"actor_state_dict": sd}, path)
    return path


# ------------------------------------------------------------------------------------------------ the meta and layout
def test_the_clock_term_round_trips_and_is_refused_out_of_range():
    assert clock_term(4.0) == "clock:4.0" and policy_clock_hz({"obs_terms_extra": [clock_term(3.5)]}) == 3.5
    assert policy_clock_hz({}) is None and policy_clock_hz({"obs_terms_extra": ["heading_error"]}) is None
    for bad in (0.0, 12.0):
        with pytest.raises(ValueError):
            clock_term(bad)
    for extra in (["clock"], ["clock:12"], ["clock:4", "heading_error"], ["clock:4", "clock:4"]):
        with pytest.raises(ValueError):
            policy_clock_hz({"obs_terms_extra": extra})


def test_the_clock_is_the_firmwares_at_phase_zero_and_trainings_at_any_phase():
    for k in (0, 1, 7, 50, 12345):
        t = k * CONTROL_DT
        a = 2.0 * math.pi * 4.0 * t                                    # policy_core.c POL_IN_CLOCK
        assert np.allclose(clock_obs(t, 4.0), [math.sin(a), math.cos(a)], atol=1e-6)
        phi = (0.3 + 4.0 * t) % 1.0                                    # walker.schedule.phase
        assert np.allclose(clock_obs(t, 4.0, 0.3), [math.sin(2 * math.pi * phi), math.cos(2 * math.pi * phi)],
                           atol=1e-6)


def test_the_input_stacks_the_clock_as_its_own_block_last():
    meta = {"history": 3, "obs_terms_extra": [clock_term(4.0)]}
    inp = PolicyInput(meta)
    assert inp.size == 47 * 3 and obs_size(clock=True) == 47 and obs_terms(clock=True)[-1][0] == "clock"
    frames = [assemble_observation(np.full(3, k), np.zeros(3), (0.1, 0, 0), np.zeros(12), np.zeros(12),
                                   np.zeros(12)) for k in range(4)]
    for k, f in enumerate(frames):
        x = inp(f, k)
    assert x.shape == (141,)
    assert np.array_equal(x[:9], [1, 1, 1, 2, 2, 2, 3, 3, 3])          # ang_vel's frames, oldest first
    want = np.concatenate([clock_obs(k * CONTROL_DT, 4.0) for k in (1, 2, 3)])
    assert np.allclose(x[-6:], want)                                   # the clock's frames, the last block
    x0 = inp(frames[0], 0)                                             # a new run: every slot the first frame
    assert np.allclose(x0[-6:], np.tile(clock_obs(0.0, 4.0), 3)) and np.array_equal(x0[:9], np.zeros(9))
    with pytest.raises(ValueError):
        inp(np.zeros(47), 1)                                           # it appends the clock itself


def test_export_names_the_clock_and_the_runner_feeds_it(tmp_path):
    from mp4_rl.deploy.runner import runner as rn
    ck = random_checkpoint(tmp_path / "m.pt", 47 * 10)
    pol = NumpyPolicy(export(ck, tmp_path / "exp", scale=SCALE, history=10, clock_hz=4.0))
    assert pol.meta["obs_terms_extra"] == ["clock:4.0"] and policy_clock_hz(pol.meta) == 4.0
    assert rn.layout_refusal(pol) is None
    plain = NumpyPolicy(export(random_checkpoint(tmp_path / "p.pt", 45), tmp_path / "plain", scale=SCALE))
    assert "obs_terms_extra" not in plain.meta and rn.layout_refusal(plain) is None
    with pytest.raises(AssertionError):
        export(ck, tmp_path / "bad", scale=SCALE, history=10)        # 470 inputs are not 45 x 10
    wrong = dict(pol.meta, history=9)
    pol.meta = wrong
    assert "inputs" in rn.layout_refusal(pol)
    pol.meta = dict(wrong, history=10, obs_terms_extra=["clock"])
    assert "layout" in rn.layout_refusal(pol)
    # the runner's act: the policy on the input PolicyInput builds (the clock from the mode's start)
    pol.meta = dict(wrong, history=10)
    act, ref = rn.policy_act(pol), PolicyInput(pol.meta)
    rng = np.random.default_rng(1)
    for k in range(5):
        o = rng.normal(size=45).astype(np.float32)
        assert np.array_equal(act(o, k), pol(ref(o, k)))


def test_export_cli_takes_the_runs_clock(tmp_path, monkeypatch):
    """``common.export`` on a run with a gait schedule: the meta's clock and the schedule in the folder's config."""
    from mp4_rl.common import export as ex
    run = tmp_path / "run"
    run.mkdir()
    ck = random_checkpoint(run / "model_9.pt", 47 * 10)
    (run / "config.json").write_text(json.dumps({"task": {"options": {"action_scale": SCALE, "history": 10}},
                                                 "gait_schedule": {"gait": "bound", "clock_hz": 4.0}}))
    monkeypatch.setattr(sys, "argv", ["export", str(ck), str(tmp_path / "out")])
    ex.main()
    pol = NumpyPolicy(tmp_path / "out" / "policy.npz")
    assert policy_clock_hz(pol.meta) == 4.0 and pol.meta["history"] == 10
    cfg = json.loads((tmp_path / "out" / "config.json").read_text())
    assert cfg["gait_schedule"]["clock_hz"] == 4.0


# ------------------------------------------------------------------------------------------------ against training
def clean_actor(cfg) -> None:
    """The actor's terms without noise: the same signals as the anchor group (the 45 a robot would measure)."""
    for term in cfg.observations["actor"].terms.values():
        if "noisy" in (term.params or {}):
            term.params = {**term.params, "noisy": False}


def compare_with_training(env, actor, pol, steps: int) -> dict:
    """Step ``env`` with ``actor`` (the torch reference); at each step build every robot's network input with
    ``PolicyInput`` from the anchor group's 45 floats (its clock at the robot's own training phase, from the start of
    its episode) and compare it with the actor's observation, and the exported policy's action with the actor's."""
    import torch
    n = env.num_envs
    obs, _ = env.reset()
    inputs, k = [None] * n, np.zeros(n, dtype=int)
    worst_obs = worst_act = worst_net = biggest = 0.0
    resets = 0
    for _ in range(steps):
        with torch.no_grad():
            a_ref = actor(obs["actor"]).numpy()
        lb = env.episode_length_buf.cpu().numpy()
        for i in range(n):
            if lb[i] == 0:                                 # a new episode: a new run on the robot
                inputs[i], k[i] = PolicyInput(pol.meta, phase0=float(env.clock_phi0[i])), 0
                resets += 1
            x = inputs[i](obs["anchor"][i].cpu().numpy(), int(k[i]))
            k[i] += 1
            worst_obs = max(worst_obs, float(np.abs(x - obs["actor"][i].cpu().numpy()).max()))
            worst_act = max(worst_act, float(np.abs(pol(x) - a_ref[i]).max()))
            worst_net = max(worst_net, float(np.abs(pol(obs["actor"][i].cpu().numpy()) - a_ref[i]).max()))
            biggest = max(biggest, float(np.abs(a_ref[i]).max()))
        obs, *_ = env.step(torch.from_numpy(a_ref).clamp(-1.0, 1.0))
    return {"obs": worst_obs, "act": worst_act, "net": worst_net, "max_act": biggest, "episodes": resets}


OBS_TOL = 1e-5          # float32 terms copied exactly; the clock's phase in float32 (training) against double


def test_the_robots_input_is_the_training_environments(tmp_path):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from mp4_rl.common.actor import load_actor
    from mp4_rl.skills.walker import train
    (tmp_path / "config.json").write_text(json.dumps({"task": {"options": {"action_scale": SCALE, "history": 10}}}))
    a = train.build_parser().parse_args(["--resume", str(tmp_path / "model_0.pt"), "--scratch", "--terrain", "flat",
                                         "--gait-schedule", "bound", "--clock-hz", "4", "--envs", "4", "--device",
                                         "cpu", "--seed", "3"])
    b = train.build_env(a)
    clean_actor(b.env_cfg)
    env = ManagerBasedRlEnv(cfg=b.env_cfg, device="cpu")
    try:
        assert env.observation_manager.active_terms["actor"][-1] == "clock"
        ck = random_checkpoint(tmp_path / "model_1.pt", env.observation_manager.group_obs_dim["actor"][0])
        pol = NumpyPolicy(export(ck, tmp_path / "exp", scale=SCALE, history=10, clock_hz=4.0))
        assert pol.layers[0][0].shape[1] == 470 == PolicyInput(pol.meta).size
        r = compare_with_training(env, load_actor(ck, device="cpu"), pol, steps=30)
    finally:
        env.close()
    print("comparison", r)
    assert r["obs"] < OBS_TOL and r["act"] < fixture_tolerance(r["max_act"]), r


CHECKPOINT = os.environ.get("MP4_CLOCK_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="MP4_CLOCK_CHECKPOINT not set")
def test_a_trained_clock_policy_against_its_own_environment(tmp_path, monkeypatch):
    from mjlab.envs import ManagerBasedRlEnv

    from mp4_rl.common.actor import load_actor
    from mp4_rl.skills.walker.train import run_env
    from mp4_rl.common import export as ex
    ck = Path(CHECKPOINT).resolve()
    monkeypatch.setattr(sys, "argv", ["export", str(ck), str(tmp_path / "exp")])
    ex.main()
    pol = NumpyPolicy(tmp_path / "exp" / "policy.npz")
    b, _ = run_env(ck, 4, "cpu", 3)
    clean_actor(b.env_cfg)
    env = ManagerBasedRlEnv(cfg=b.env_cfg, device="cpu")
    try:
        r = compare_with_training(env, load_actor(ck, device="cpu"), pol, steps=100)
    finally:
        env.close()
    print("comparison", r)
    assert r["obs"] < OBS_TOL and r["act"] < fixture_tolerance(r["max_act"]), r
