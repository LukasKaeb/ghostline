"""Refit where hidden drones turn up again. Overwrites autotrack/returns.npz unless --out says otherwise.

uv run --with torch python scripts/train_returns.py flights

Simulates the flights into the folder first. Finished ones are kept, so an interrupted call can be repeated.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from autotrack.city import CHALLENGES, DT, build_city
from autotrack.returns import _LOWER, _SIDE, LONGEST, outlook, scales, to_heading

BLOCK = ("fast", "fast", "mix", "city", "maze", "storm", "fast", "evasive")
WAYS = 6  # places where the drone may turn up, each with its own uncertainty


def simulate(seed: int, folder: Path, seconds: float = 120, examples: int = 3000) -> None:
    """Pairs of moments in the same flight. The first one gets the errors of a typical estimate."""
    target = folder / f"{seed}.npz"
    if target.exists():
        return
    mode, rng = BLOCK[seed % len(BLOCK)], np.random.default_rng(seed)
    sim, _ = build_city(seed, challenge=replace(CHALLENGES["city"], racing=0.5) if mode == "mix" else CHALLENGES[mode])
    flights: dict[int, list] = {}
    for _ in range(round(seconds / DT)):
        sim.advance(DT)
        for d in sim.active:
            flights.setdefault(d.id, []).append(np.r_[d.position, d.velocity])
    starts, ends, tops, gaps = [], [], [], []
    share = np.array([len(f) for f in flights.values()]) / sum(len(f) for f in flights.values())
    for flight, count in zip(flights.values(), rng.multinomial(examples, share)):
        flight = np.array(flight)
        top = np.maximum.accumulate(np.linalg.norm(flight[:, 3:], axis=1))
        first = rng.integers(len(flight), size=count)
        steps = (1 / DT + rng.random(count) ** 1.5 * (LONGEST - 1) / DT).astype(int)
        first, steps = first[first + steps < len(flight)], steps[first + steps < len(flight)]
        starts.append(flight[first])
        ends.append(flight[first + steps])
        tops.append(top[first])
        gaps.append(steps * DT)
    start, end, top, gap = (np.concatenate(part) for part in (starts, ends, tops, gaps))
    sigmas = rng.uniform((2, 2, 1, 1.5, 1.5, 0.5), (7, 7, 4, 6.5, 6.5, 2), start.shape)
    start = start + sigmas * rng.normal(size=start.shape)
    blocked, numbers = outlook(start, sigmas**2, top, gap, sim.obstacles, sim.flight_box)
    end[:, :3] -= start[:, :3]
    moved = (to_heading(start[:, 3:]) @ end[..., None])[..., 0] / scales(gap)
    part = target.with_suffix(".part")
    with part.open("wb") as file:
        np.savez_compressed(file, blocked=blocked, numbers=numbers, moved=moved.astype(np.float32))
    part.rename(target)


def train(files: list[Path], hidden: int, steps: int, out: Path) -> None:
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self, places: int, numbers: int):
            super().__init__()
            self.map, self.numbers = nn.Linear(places, hidden), nn.Linear(numbers, hidden)
            self.join, self.deep = nn.Linear(2 * hidden, hidden), nn.Linear(hidden, hidden)
            self.out = nn.Linear(hidden, WAYS * 28)
            with torch.no_grad():  # start with different places, or they would all learn the same
                self.out.weight.mul_(0.1)
                self.out.bias.view(WAYS, -1)[:, 1:7].normal_(0, 0.5)

        def forward(self, blocked, numbers):
            bend = nn.functional.silu
            h = bend(self.join(torch.cat((bend(self.map(blocked)), bend(self.numbers(numbers))), dim=-1)))
            return self.out(h + bend(self.deep(h))).unflatten(-1, (WAYS, 28))

    def surprise(raw, moved):
        """Negative log likelihood, as in Returns.log_density but without its units."""
        root = torch.zeros(*raw.shape[:2], 6, 6, device=raw.device)
        root[..., rows, columns] = torch.where(diagonal, torch.exp(raw[..., 7:].clamp(-4, 2) - 0.5), raw[..., 7:])
        off = torch.linalg.solve_triangular(root, (moved[:, None] - raw[..., 1:7])[..., None], upper=False)[..., 0]
        density = -off.square().sum(-1) / 2 - torch.diagonal(root, dim1=-2, dim2=-1).log().sum(-1) - 3 * np.log(2 * np.pi)
        return -torch.logsumexp(torch.log_softmax(raw[..., 0], -1) + density, -1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rows, columns = (torch.tensor(i, device=device) for i in _LOWER)
    diagonal = rows == columns
    parts = [dict(np.load(file)) for file in files]
    checks = np.concatenate([np.full(len(p["moved"]), i % 12 == 0) for i, p in enumerate(parts)])  # whole flights
    data = [np.concatenate([p[name] for p in parts]) for name in ("blocked", "numbers", "moved")]
    known, new = ([torch.from_numpy(part[chosen]).to(device) for part in data] for chosen in (~checks, checks))
    print(f"{len(files)} flights, {len(known[0])} examples and {len(new[0])} checks", flush=True)
    model = Model(known[0].shape[1], known[1].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.002, total_steps=steps, pct_start=0.1)
    for step in range(1, steps + 1):
        chosen = torch.randint(len(known[0]), (2048,), device=device)
        blocked, numbers, moved = (part[chosen] for part in known)
        # Mirror left and right in half of the examples.
        flip = torch.rand(len(moved), device=device) < 0.5
        mirrored = blocked.unflatten(1, (len(_SIDE), -1)).flip(2).flatten(1)
        blocked = torch.where(flip[:, None], mirrored, blocked).float()
        sign = torch.where(flip, -1.0, 1.0)
        numbers[:, 0] *= sign
        moved[:, [1, 4]] *= sign[:, None]
        loss = surprise(model(blocked, numbers), moved).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % (steps // 5) == 0:
            with torch.no_grad():
                error = np.mean([surprise(model(b.float(), n), m).mean().item() for b, n, m in zip(*(p.split(8192) for p in new))])
            print(f"Step {step}, surprise {loss.item():.3f}, on new flights {error:.3f}", flush=True)
    np.savez_compressed(out, **{name: value.cpu().numpy().astype(np.float16) for name, value in model.state_dict().items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=int, default=3000, help="first seed. Tests and benchmarks use seeds below 1000")
    parser.add_argument("--runs", type=int, default=640)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "autotrack" / "returns.npz")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first, args.first + args.runs)
    with ProcessPoolExecutor(args.jobs, get_context("spawn")) as pool:
        list(pool.map(partial(simulate, folder=args.folder), seeds))
    train([args.folder / f"{seed}.npz" for seed in seeds], args.hidden, args.steps, args.out)


if __name__ == "__main__":
    main()
