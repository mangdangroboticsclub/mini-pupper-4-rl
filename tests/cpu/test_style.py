"""The style reward (mp4_rl/skills/walker/style.py): clip pairs come out one policy step apart, and the discriminator
learns to pay reference-like pairs more than unlike ones."""
import numpy as np
import pytest
import torch

from mp4_rl.skills.walker import style as st


def write_clip(path, K: int = 50, hz: float = 4.0, amp: float = 0.4):
    ph = np.arange(K) / K
    q = amp * np.sin(2 * np.pi * ph)[None, :, None] * np.ones((1, K, 12))
    pitch = 0.1 * np.cos(2 * np.pi * ph)[None]
    np.savez(path, q_rel=q.astype(np.float32), pitch=pitch.astype(np.float32), clock_hz=np.float32(hz),
             v=np.array([0.3], np.float32))


def test_clip_pairs_are_one_policy_step_apart_and_wrap(tmp_path):
    write_clip(tmp_path / "c.npz")
    pairs = st.clip_pairs([tmp_path / "c.npz"], 0.02)                   # 4 frames of 5 ms
    assert pairs.shape == (50, 26)
    s = np.load(tmp_path / "c.npz")["q_rel"][0, :, 0]
    assert float(pairs[0, 13]) == pytest.approx(float(s[4]), abs=1e-6)
    assert float(pairs[49, 13]) == pytest.approx(float(s[3]), abs=1e-6)   # wraps to the stride's start


def test_the_discriminator_pays_the_big_stride_over_a_cramped_one_and_standing(tmp_path):
    torch.manual_seed(0)
    write_clip(tmp_path / "big.npz", amp=0.4)
    write_clip(tmp_path / "small.npz", amp=0.1)
    ref = st.clip_pairs([tmp_path / "big.npz"], 0.02)
    cramped = st.clip_pairs([tmp_path / "small.npz"], 0.02).repeat(20, 1)
    still = torch.zeros(1000, 26)
    for policy in (cramped, still):
        prior = st.StylePrior(ref, lr=1e-3, w_gp=1.0, batch=512, buffer=8192)
        prior.store(policy + 0.01 * torch.randn_like(policy))
        for _ in range(500):
            prior.update()
        assert float(prior.reward(ref).mean()) > 0.8
        assert float(prior.reward(policy).mean()) < 0.3
        assert prior.last["d_ref"] > prior.last["d_policy"]


def test_too_few_stored_pairs_skip_the_update(tmp_path):
    write_clip(tmp_path / "c.npz")
    prior = st.StylePrior(st.clip_pairs([tmp_path / "c.npz"], 0.02), batch=256)
    assert prior.update() == {}


def test_a_sequence_clip_does_not_wrap_and_skips_dropped_frames(tmp_path):
    T = 40
    q = np.tile(np.arange(T, dtype=np.float32)[None, :, None], (1, 1, 12))
    q[0, 20] = np.nan                                                  # a dropped frame
    np.savez(tmp_path / "seq.npz", q_rel=q, pitch=np.zeros((1, T), np.float32), dt=np.float32(0.005))
    pairs = st.clip_pairs([tmp_path / "seq.npz"], 0.02)                 # 4 frames apart
    assert np.isfinite(pairs.numpy()).all()
    assert len(pairs) == (T - 4) - 2                                   # the pairs starting and ending at frame 20
    assert float(pairs[0, 13] - pairs[0, 0]) == pytest.approx(4.0)
