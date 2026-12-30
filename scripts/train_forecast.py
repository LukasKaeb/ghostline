"""Refit the viewer forecast from simulated flights. Overwrites autotrack/forecast.npz unless --out says otherwise.

uv run python scripts/forecast_data.py flights
uv run python scripts/forecast_data.py checks --first 500 --modes fast city maze storm --runs 96
uv run --with torch python scripts/train_forecast.py flights checks
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from autotrack.forecast import _AXES, _ORDER, FORECAST_SECONDS, FORECAST_STEPS

VECTORS = 12  # the first inputs are vectors, the last ones the surroundings, and plain numbers are in between
HORIZONS = np.arange(1, FORECAST_SECONDS + 1)[:, None]
SCANS = np.arange(1, FORECAST_SECONDS + 1) * FORECAST_STEPS // FORECAST_SECONDS


class Model(nn.Module):
    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.r = nn.GRU(inputs, hidden, batch_first=True)
        self.d = nn.Linear(inputs + hidden, hidden)
        self.o = nn.Linear(hidden, 3 * FORECAST_SECONDS)

    def forward(self, x):
        state = torch.cat((x, self.r(x)[0]), dim=-1)
        return self.o(nn.functional.silu(self.d(state))).unflatten(-1, (FORECAST_SECONDS, 3))

    def arrays(self) -> dict[str, np.ndarray]:
        """The names and layout that autotrack.forecast reads."""
        w = {name: value.detach().cpu().numpy() for name, value in self.state_dict().items()}
        size = self.r.hidden_size
        first, second = w["r.bias_ih_l0"].copy(), w["r.bias_hh_l0"]
        first[: 2 * size] += second[: 2 * size]
        return {
            "r.Wx": w["r.weight_ih_l0"], "r.Wh": w["r.weight_hh_l0"], "r.b": first, "r.bhn": second[2 * size:],
            **{name: w[name] for name in ("d.weight", "d.bias", "o.weight", "o.bias")}}


def load(folder: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[str, int]]]:
    """Inputs and targets of every track, and the run it belongs to. Targets are offsets from constant velocity."""
    tracks, runs = [], []
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as archive:
            run = dict(archive)
        position, velocity = run["state"][:, None, :3], run["state"][:, None, 3:]
        target = (run["future"][:, SCANS] - position - HORIZONS * velocity) / (10 * HORIZONS)
        target[~np.isfinite(target).all(axis=(1, 2))] = np.nan
        for sequence in np.unique(run["sequence"]):
            rows = run["sequence"] == sequence
            tracks.append((run["features"][rows].clip(-4, 4), target[rows].astype(np.float32)))
            runs.append((str(run["mode"]), int(run["seed"])))
    return tracks, runs


class Tracks:
    """All tracks on the device, so that a batch costs no time on the processor."""

    def __init__(self, tracks, device):
        self.lengths = np.array([len(x) for x, _ in tracks])
        self.length = torch.tensor(self.lengths, device=device)
        self.start = torch.cumsum(self.length, 0) - self.length
        self.x, self.y = (torch.from_numpy(np.concatenate(part)).to(device) for part in zip(*tracks))

    def batch(self, chosen: np.ndarray):
        """Padded inputs and targets of some tracks."""
        i = torch.from_numpy(chosen).to(self.x.device)
        scan = torch.arange(int(self.lengths[chosen].max()), device=self.x.device)
        inside = scan < self.length[i, None]
        rows = self.start[i, None] + torch.where(inside, scan, 0)
        return self.x[rows] * inside[..., None], torch.where(inside[..., None, None], self.y[rows], torch.nan)


def turn(x, axes, order):
    """Turn or mirror the whole city."""
    vectors, rest = x[..., :3 * VECTORS], x[..., 3 * VECTORS:]
    numbers, around = rest[..., :-len(order)], rest[..., -len(order):]
    vectors = (vectors.unflatten(-1, (VECTORS, 3)) @ axes).flatten(-2)
    return torch.cat((vectors, numbers, around[..., order]), dim=-1)


@torch.no_grad()
def check(model, tracks: Tracks, runs, symmetries) -> dict[str, float]:
    """Mean distance after two seconds, in metres. Every run counts the same, as in the benchmark."""
    errors: dict = {run: [] for run in runs}
    by_length = np.argsort(tracks.lengths)
    for i in range(0, len(runs), 128):
        chosen = by_length[i:i + 128]
        x, y = tracks.batch(chosen)
        guess = sum(model(turn(x, axes, order)) @ axes.T for axes, order in symmetries) / len(symmetries)
        distance = 10 * FORECAST_SECONDS * (guess - y)[:, :, -1].norm(dim=-1).cpu().numpy()
        for j, row in zip(chosen, distance):
            errors[runs[j]].extend(row[np.isfinite(row)])
    means = {run: np.mean(e) for run, e in errors.items() if e}
    return {mode: round(float(np.mean([e for (m, _), e in means.items() if m == mode])), 2)
            for mode in sorted({m for m, _ in means})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flights", type=Path)
    parser.add_argument("checks", type=Path, help="flights that only measure progress")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "autotrack" / "forecast.npz")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    tracks, runs = load(args.flights)
    check_tracks, check_runs = load(args.checks)
    if set(runs) & set(check_runs):
        parser.error("both folders contain the same run")
    tracks = [t for t in tracks if np.isfinite(t[1]).any()]
    tracks, checks = Tracks(tracks, device), Tracks(check_tracks, device)
    lengths = tracks.lengths
    print(f"{len(set(runs))} runs, {len(lengths)} tracks, {lengths.sum()} scans", flush=True)
    symmetries = [(torch.tensor(axes, device=device), torch.tensor(order, device=device)) for axes, order in zip(_AXES, _ORDER)]
    model = Model(tracks.x.shape[1], args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.003, total_steps=args.steps, pct_start=0.1)
    batches: list[np.ndarray] = []
    for step in range(1, args.steps + 1):
        if not batches:  # one pass over all tracks, with similar lengths together
            order = np.argsort(lengths + rng.uniform(0, 25, len(lengths)))
            batches = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
            rng.shuffle(batches)
        x, y = tracks.batch(batches.pop())
        axes, order = symmetries[rng.integers(len(symmetries))]
        known = torch.isfinite(y[:, :, -1, 0])
        miss = model(turn(x, axes, order)) - torch.nan_to_num(y) @ axes
        loss = torch.sqrt(0.0025 + miss.square().sum(-1))[known].mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % (args.steps // 5) == 0:
            print(f"Step {step}, metres after two seconds: {check(model, checks, check_runs, symmetries)}", flush=True)
    np.savez(args.out, **model.arrays())


if __name__ == "__main__":
    main()
