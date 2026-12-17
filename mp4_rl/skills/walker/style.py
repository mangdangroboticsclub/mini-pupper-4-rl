"""A style reward from reference motion clips: an adversarial motion prior (Escontrela et al., "Adversarial Motion
Priors Make Good Substitutes for Complex Reward Functions", arXiv 2203.15103; Peng et al., AMP, arXiv 2104.02180).

A discriminator D learns to tell pairs of successive states (s, s') taken from reference clips from pairs the policy
produces; the policy is paid for pairs that look like the clips:

    r_style = max(0, 1 - 0.25 (D(s, s') - 1)^2)

trained with the least-squares loss E_ref[(D - 1)^2] + E_policy[(D + 1)^2] plus a gradient penalty on the reference
pairs, w_gp E_ref[|grad D|^2].

- **A state** is the servo positions about the policy's stand (12, rad; the action term's ``true_rel``) and the body's
  pitch (rad, nose down positive, as ``schedule.r_reference``), so a clip needs only ``q_rel`` and ``pitch``: periodic strides
  (``clock_hz``; ``tools/make_reference.py`` writes them) or recorded sequences (``dt``; ``tools/retarget_dog.py``
  writes them). Pairs are taken one policy step (``step_dt``) apart.
- **Online:** the discriminator lives in the reward term and trains while the policy collects its rollouts: each call
  stores the robots' (s, s') pairs in a replay buffer and takes one minibatch step (policy pairs from the buffer,
  reference pairs from the clips). PPO is unchanged. The discriminator is not saved with the policy: a resumed run
  starts a new one.
- Features are normalised by the reference pairs' mean and spread (fixed at the start).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

STATE = 13                                  # 12 servo positions + pitch


def clip_pairs(paths, step_dt: float) -> torch.Tensor:
    """(N, 2 * STATE) successive-state pairs, ``step_dt`` apart, from every clip in ``paths``. A clip is an .npz with
    ``q_rel`` (G, K, 12) and ``pitch`` (G, K), and either ``clock_hz`` (each row one periodic stride: pairs wrap) or
    ``dt`` (each row a recorded sequence sampled every ``dt`` s: pairs do not wrap; NaN frames, dropped in a
    retargeting, break the sequence)."""
    out = []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        q, pitch = np.asarray(d["q_rel"], np.float32), np.asarray(d["pitch"], np.float32)
        s = np.concatenate([q, pitch[..., None]], -1)        # (G, K, 13)
        if "dt" in d.files:
            lag = max(1, int(round(step_dt / float(d["dt"]))))
            pairs = np.concatenate([s[:, :-lag], s[:, lag:]], -1).reshape(-1, 2 * STATE)
            pairs = pairs[np.isfinite(pairs).all(-1)]
        else:
            K = q.shape[1]
            lag = max(1, int(round(step_dt * float(d["clock_hz"]) * K)))     # frames per policy step
            pairs = np.concatenate([s, np.roll(s, -lag, axis=1)], -1).reshape(-1, 2 * STATE)
        out.append(pairs)
    if not out or not sum(len(x) for x in out):
        raise ValueError("no style clips")
    return torch.as_tensor(np.concatenate(out), dtype=torch.float32)


class StylePrior(nn.Module):
    """The discriminator and its training: ``update(policy_pairs)`` takes one step, ``reward(pairs)`` pays."""

    def __init__(self, ref_pairs: torch.Tensor, hidden=(256, 256), lr: float = 1e-4, w_gp: float = 10.0,
                 batch: int = 1024, buffer: int = 200_000, device="cpu"):
        super().__init__()
        self.ref = ref_pairs.to(device)
        self.mean = self.ref.mean(0)
        self.std = self.ref.std(0).clamp(min=1e-3)
        layers, n = [], 2 * STATE
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ELU()]
            n = h
        layers.append(nn.Linear(n, 1))
        self.net = nn.Sequential(*layers).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.w_gp, self.batch = w_gp, batch
        self.buf = torch.zeros(buffer, 2 * STATE, device=device)
        self.n = 0                                           # pairs stored so far (the buffer wraps)
        self.last = {}

    def d(self, pairs: torch.Tensor) -> torch.Tensor:
        return self.net((pairs - self.mean) / self.std).squeeze(-1)

    def reward(self, pairs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return (1.0 - 0.25 * (self.d(pairs) - 1.0) ** 2).clamp(min=0.0)

    def store(self, pairs: torch.Tensor) -> None:
        k, cap = len(pairs), len(self.buf)
        idx = (torch.arange(k, device=self.buf.device) + self.n) % cap
        self.buf[idx] = pairs.detach()
        self.n += k

    def update(self) -> dict:
        have = min(self.n, len(self.buf))
        if have < self.batch:
            return {}
        pol = self.buf[torch.randint(have, (self.batch,), device=self.buf.device)]
        ref = self.ref[torch.randint(len(self.ref), (self.batch,), device=self.ref.device)].clone().requires_grad_(True)
        d_ref, d_pol = self.d(ref), self.d(pol)
        grad = torch.autograd.grad(d_ref.sum(), ref, create_graph=True)[0]
        loss = ((d_ref - 1) ** 2).mean() + ((d_pol + 1) ** 2).mean() + self.w_gp * (grad ** 2).sum(-1).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.last = {"d_ref": float(d_ref.detach().mean()), "d_policy": float(d_pol.detach().mean()),
                     "loss": float(loss.detach())}
        return self.last


def state_now(env) -> torch.Tensor:
    """(n, STATE) the robots' servo positions about the stand and their pitch."""
    from mp4_rl.common import mdp
    q = mdp.servo_action(env).true_rel()
    g = env.scene["robot"].data.projected_gravity_b
    return torch.cat([q, torch.atan2(g[:, 0], -g[:, 2])[:, None]], -1)


def _manager_term_base():
    from mjlab.managers.manager_base import ManagerTermBase
    return ManagerTermBase


class StyleReward(_manager_term_base()):
    """The reward term (module docstring): params ``clips`` (a list of .npz paths), ``lr``, ``w_gp``."""

    def __init__(self, cfg, env):
        super().__init__(env)
        p = cfg.params
        paths = [str(Path(x)) for x in p["clips"]]
        self.prior = StylePrior(clip_pairs(paths, env.step_dt), lr=p.get("lr", 1e-4), w_gp=p.get("w_gp", 10.0),
                                device=env.device)
        self.prev = torch.zeros(env.num_envs, STATE, device=env.device)
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.fresh[ids] = True

    def __call__(self, env, clips=None, lr=None, w_gp=None):
        with torch.inference_mode(False), torch.enable_grad():
            s = state_now(env).clone()
            pairs = torch.cat([self.prev.clone(), s], -1)
            ok = ~self.fresh.clone()
            r = self.prior.reward(pairs) * ok.float()
            if ok.any():
                self.prior.store(pairs[ok])
            stats = self.prior.update()
            self.prev = s.detach()
            self.fresh = torch.zeros_like(self.fresh)
        log = env.extras.setdefault("log", {})
        for k, v in stats.items():
            log[f"Metrics/style_{k}"] = torch.tensor(v)
        return r
