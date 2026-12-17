"""The sprint: fast running trained with the Grid Adaptive command curriculum of "Rapid Locomotion via Reinforcement
Learning" (Margolis, Yang, Paigwar, Chen, Agrawal; RSS 2022, arXiv:2205.02824), on the walker's task and trainer.

The curriculum (``GridCurriculum``) keeps a weight per cell of a (vx, wz) grid. Commands are drawn from the cells with
a weight above 0, uniformly inside the cell. When a robot has tracked a cell's command well (the mean of two tracking
kernels over the command's time, both above their thresholds, without a fall), that cell and its four neighbours gain
``step`` of weight (at most 1): the commanded range grows only next to what the policy can already do, so fast runs
with fast turns, which centrifugal force makes infeasible, are never asked for before their slower neighbours work.
The paper sets a weight to 1 at once; its released code (github.com/Improbable-AI/rapid-locomotion-rl) adds 0.2 per
success, which is the default here.

``SprintOptions`` are the sprint's settings on top of ``walker.task.WalkerOptions`` (kept apart from them, so a run
without a sprint has exactly the walker's options): the grid, the share of commands drawn from it, the tracking kernels
and the penalty on a sinking body. ``walker.task.make_walker_env_cfg(opt, sprint)`` builds the env with them;
``python -m mp4_rl.skills.walker.train --sprint-share ...`` sets them from the command line.

Running straight (``heading_share``, ``heading_weight``): on the robot a forward command runs with the heading loop
closed (the firmware's PI loop, as ``common.heading.pi_step``), so what keeps it straight is how well the policy follows
the loop's small yaw-rate corrections at speed. Grid commands draw their yaw rate uniformly inside a cell, so a policy
trained on them alone rarely runs exactly straight at speed and follows small corrections poorly there (the first
SKU1 sprint: 0.57 m off its line after 8 s at 0.7 m/s with the loop). A share of the sprint commands is then held by
the loop, as on the robot, and pays for the heading kept.

This module needs torch only (no simulation), so its tests run in the CPU install.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import torch

SPRINT_MODE = 5         # RelativeHeadingCommand.omni_mode of a command drawn from the grid


@dataclass
class SprintOptions:
    share: float = 0.6                  # of the resamples on the non-stair columns: drawn from the grid
    vx: tuple = (-0.3, 1.5)             # m/s: the grid's limits (the paper: +-4 m/s on a 9 kg robot with 30 cm legs)
    wz: tuple = (-3.0, 3.0)             # rad/s
    bin: tuple = (0.1, 0.5)             # m/s, rad/s: a cell's size (the paper: 0.5, 0.5)
    init_vx: tuple = (-0.2, 0.3)        # the cells open at the start: about what the walker already does
    init_wz: tuple = (-1.0, 1.0)
    thresholds: tuple = (0.8, 0.5)      # the mean linear and yaw kernels a success needs (the released code's)
    std: tuple = (0.15, 0.5)            # m/s, rad/s: the kernels' widths, exp(-(err / std)^2)
    settle_s: float = 1.0               # s after a new command not scored (the speed-up from the last command)
    min_s: float = 3.0                  # s of scored time a command needs to be judged
    step: float = 0.2                   # weight a success adds to its cell and the four neighbours
    grid_json: str | None = None        # a grid saved by an earlier run (``GridCurriculum.save``): start from its weights
    track_lin_std: float = 0.10         # m/s: the reward track_lin_vel's kernel width (the walker's 0.10)
    track_ang_std: float = 0.25         # rad/s: the reward track_ang_vel's (the walker's 0.25)
    base_sink: float = 0.0              # weight (< 0) per second of base_sink_l2 (m^2): the body lower than its stand
    base_sink_margin_mm: float = 5.0    # ... by more than this
    heading_share: float = 0.0          # of the sprint commands: held by the heading loop, as on the robot (wz from the
                                        # PI loop holding the heading they were drawn at; not judged by the grid)
    heading_weight: float = 0.0         # weight per second of sprint_heading_hold on those: exp(-(err / heading_std)^2)
    heading_std: float = 0.10           # rad: its width (0.1 rad = 5.7 deg)
    mirror_wz: bool = False             # a success also opens the mirrored cell (wz -> -wz): left and right turns get
                                        # the same practice (the grid otherwise samples more of the side that succeeds
                                        # first, and the other side falls behind)

    def __post_init__(self):
        if not 0.0 < self.share <= 1.0:
            raise ValueError(f"sprint share {self.share}: in (0, 1]")
        for name in ("vx", "wz", "bin", "init_vx", "init_wz", "thresholds", "std"):
            v = tuple(float(x) for x in getattr(self, name))
            if len(v) != 2:
                raise ValueError(f"sprint {name}: two values, not {v}")
            setattr(self, name, v)
        if min(self.bin) <= 0 or min(self.std) <= 0:
            raise ValueError("sprint bin and std: > 0")
        if not all(0.0 < t < 1.0 for t in self.thresholds):
            raise ValueError(f"sprint thresholds {self.thresholds}: each in (0, 1)")
        if self.settle_s < 0 or self.min_s <= 0 or not 0.0 < self.step <= 1.0:
            raise ValueError("sprint settle_s >= 0, min_s > 0, step in (0, 1]")
        if self.base_sink > 0:
            raise ValueError("sprint base_sink: a penalty (<= 0)")
        if self.track_lin_std <= 0 or self.track_ang_std <= 0:
            raise ValueError("sprint track stds: > 0")
        if not 0.0 <= self.heading_share <= 1.0 or self.heading_std <= 0:
            raise ValueError("sprint heading_share in [0, 1], heading_std > 0")
        if self.heading_weight < 0 or (self.heading_weight and not self.heading_share):
            raise ValueError("sprint heading_weight: >= 0, and only with heading_share > 0")

    def grid(self, device="cpu") -> "GridCurriculum":
        g = GridCurriculum(self.vx, self.wz, self.bin, self.init_vx, self.init_wz, step=self.step, device=device,
                           mirror_wz=self.mirror_wz)
        if self.grid_json:
            g.load(self.grid_json)
        return g


def _edges(lo: float, hi: float, size: float, name: str) -> torch.Tensor:
    n = (hi - lo) / size
    if hi <= lo or abs(n - round(n)) > 1e-6:
        raise ValueError(f"sprint {name}: ({lo}, {hi}) is not a whole number of {size} cells")
    return lo + size * torch.arange(int(round(n)) + 1, dtype=torch.float64)


class GridCurriculum:
    """Weights on the cells of a (vx, wz) grid. Cell (i, j) is vx in [vx_edges[i], vx_edges[i + 1]) and wz in
    [wz_edges[j], wz_edges[j + 1]); a flat cell index is i * n_wz + j. At the start the cells whose centres lie inside
    the initial box have weight 1, the others 0."""

    def __init__(self, vx: tuple, wz: tuple, bin: tuple, init_vx: tuple, init_wz: tuple, step: float = 0.2,
                 device="cpu", mirror_wz: bool = False):
        self.device = torch.device(device)
        self.mirror_wz = bool(mirror_wz)
        if self.mirror_wz and (abs(float(wz[0]) + float(wz[1])) > 1e-9 or abs(float(init_wz[0]) + float(init_wz[1])) > 1e-9):
            raise ValueError("sprint mirror_wz: the wz range and its initial box must be symmetric about 0")
        self.vx_edges = _edges(float(vx[0]), float(vx[1]), float(bin[0]), "vx").to(self.device)
        self.wz_edges = _edges(float(wz[0]), float(wz[1]), float(bin[1]), "wz").to(self.device)
        self.n_vx, self.n_wz = len(self.vx_edges) - 1, len(self.wz_edges) - 1
        self.size = (float(bin[0]), float(bin[1]))
        self.step = float(step)
        cx = (self.vx_edges[:-1] + self.vx_edges[1:]) / 2
        cw = (self.wz_edges[:-1] + self.wz_edges[1:]) / 2
        inx = (cx >= init_vx[0] - 1e-9) & (cx <= init_vx[1] + 1e-9)
        inw = (cw >= init_wz[0] - 1e-9) & (cw <= init_wz[1] + 1e-9)
        self.weights = (inx[:, None] & inw[None, :]).to(torch.float32)
        if not bool(self.weights.any()):
            raise ValueError("sprint: no cell's centre lies inside the initial box")
        self.trials = torch.zeros_like(self.weights)        # judged commands per cell, since the start
        self.successes = torch.zeros_like(self.weights)
        self._block = [0, 0, 0]                             # judged, succeeded, fell (since the last ``stats``)

    @property
    def n_cells(self) -> int:
        return self.n_vx * self.n_wz

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``n`` commands: vx (m/s), wz (rad/s) and each one's flat cell index. A cell is drawn in proportion to its
        weight, the command uniformly inside it."""
        idx = torch.multinomial(self.weights.flatten(), n, replacement=True)
        i, j = idx // self.n_wz, idx % self.n_wz
        u = torch.rand(n, 2, device=self.device, dtype=torch.float64)
        vx = self.vx_edges[i] + u[:, 0] * self.size[0]
        wz = self.wz_edges[j] + u[:, 1] * self.size[1]
        return vx.to(torch.float32), wz.to(torch.float32), idx

    def update(self, cells: torch.Tensor, lin: torch.Tensor, ang: torch.Tensor, thresholds: tuple,
               fell: torch.Tensor | None = None) -> int:
        """Judge finished commands: ``cells`` (flat indices), their mean linear and yaw tracking kernels, and whether
        the robot fell. A success (both kernels above their thresholds, no fall) adds ``step`` to its cell and the four
        neighbours, each at most once per call. Returns the number of successes."""
        if cells.numel() == 0:
            return 0
        ok = (lin > thresholds[0]) & (ang > thresholds[1])
        if fell is not None:
            ok &= ~fell
            self._block[2] += int(fell.sum())
        i, j = cells // self.n_wz, cells % self.n_wz
        self.trials.index_put_((i, j), torch.ones_like(lin, dtype=torch.float32), accumulate=True)
        self.successes.index_put_((i, j), ok.to(torch.float32), accumulate=True)
        self._block[0] += int(cells.numel())
        self._block[1] += int(ok.sum())
        if not bool(ok.any()):
            return 0
        grow = torch.zeros_like(self.weights, dtype=torch.bool)
        si, sj = i[ok], j[ok]
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = si + di, sj + dj
            inside = (a >= 0) & (a < self.n_vx) & (b >= 0) & (b < self.n_wz)
            grow[a[inside], b[inside]] = True
        if self.mirror_wz:
            grow |= grow.flip(1)
        self.weights = torch.where(grow, (self.weights + self.step).clamp(max=1.0), self.weights)
        return int(ok.sum())

    def extent(self) -> dict:
        """The open cells' share of the grid and their limits: the fastest forward and backward commands and the
        fastest turn that can be drawn."""
        on = self.weights > 0
        ix = on.any(1).nonzero().flatten()
        jw = on.any(0).nonzero().flatten()
        return {"area": float(on.float().mean()),
                "vx_max": float(self.vx_edges[ix.max() + 1]), "vx_min": float(self.vx_edges[ix.min()]),
                "wz_max": float(max(self.wz_edges[jw.max() + 1], -self.wz_edges[jw.min()]))}

    def stats(self) -> dict:
        """``extent`` and, over the commands judged since the last call, the share that succeeded and that fell."""
        judged, good, fell = self._block
        self._block = [0, 0, 0]
        return {**self.extent(), "success": good / judged if judged else 0.0, "fell": fell / judged if judged else 0.0,
                "judged": float(judged)}

    def to_dict(self) -> dict:
        return {"vx_edges": [round(float(x), 6) for x in self.vx_edges],
                "wz_edges": [round(float(x), 6) for x in self.wz_edges],
                "weights": [[round(float(x), 3) for x in row] for row in self.weights],
                "trials": [[int(x) for x in row] for row in self.trials],
                "successes": [[int(x) for x in row] for row in self.successes], **self.extent()}

    def save(self, path) -> None:
        """The grid as JSON: rows are vx cells (slow to fast), columns wz cells."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    def load(self, path) -> None:
        """Take the weights of a saved grid with the same cells."""
        with open(path) as f:
            d = json.load(f)
        w = torch.tensor(d["weights"], dtype=torch.float32, device=self.device)
        same = (w.shape == self.weights.shape
                and torch.allclose(torch.tensor(d["vx_edges"], dtype=torch.float64), self.vx_edges.cpu(), atol=1e-5)
                and torch.allclose(torch.tensor(d["wz_edges"], dtype=torch.float64), self.wz_edges.cpu(), atol=1e-5))
        if not same:
            raise ValueError(f"{path}: a grid with other cells than this run's")
        if not bool((w > 0).any()):
            raise ValueError(f"{path}: no open cell")
        self.weights = w.clamp(0.0, 1.0)


def kernel(err_sq: torch.Tensor, std: float) -> torch.Tensor:
    """exp(-err^2 / std^2): 1 on the command, 0.78 half a std off, 0.37 one std off."""
    return torch.exp(-err_sq / (std * std))
