"""Refit the viewer forecast on Apple silicon with 'uv run --with mlx==0.33.0 python scripts/train_forecast.py'."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from autotrack.city import CHALLENGES, DT, build_city
from autotrack.forecast import FORECAST_STEPS, FlightForecast
from autotrack.metrics import Metrics

RUNS = (
    [("fast", i) for i in (*range(16), *range(21, 41), *range(53, 87))]
    + [(mode, i) for mode in ("city", "mix") for i in range(16, 19)]
    + [(mode, 16) for mode in ("swarm", "crossing", "evasive")]
)


def examples(job):
    mode, seed = job
    challenge = replace(CHALLENGES["city"], racing=0.5) if mode == "mix" else mode
    sim, system = build_city(seed, challenge=challenge)
    centre = sim.flight_box.mean(axis=0)
    scores = Metrics(match_distance=30)
    truth, sequences, active = [], [], {}
    for step in range(round(70 / DT)):
        sim.advance(DT)
        tracks = system.step(sim.time, sim.scan)
        truth.append({d.id: d.position.copy() for d in sim.active})
        matched = scores.add(truth[-1], {t.id: t.position for t in tracks})
        labels = {t: d for d, t in matched.items()}
        active = {t: active[t] for t in tracks if t in active}
        for t in tracks:
            if t not in active:
                sequences.append([])
                active[t] = FlightForecast(), sequences[-1]
            history, rows = active[t]
            vectors, scalars = history.observe(t, centre, sim.time)
            rows.append((np.concatenate((vectors.ravel(), scalars)), step, labels.get(t.id), t.x))

    # Unmatched observations stay in the input history. Only the loss needs an origin match.
    features, targets, ages = [], [], []
    for rows in sequences:
        for age, (x, i, drone, state) in enumerate(rows):
            features.append(x)
            ages.append(age)
            target = np.full((2, 3), np.nan)
            if i + FORECAST_STEPS < len(truth) and drone in truth[i + FORECAST_STEPS]:
                for j, seconds in enumerate((1, 2)):
                    end = truth[i + round(seconds / DT)][drone]
                    target[j] = (end - state[:3] - seconds * state[3:]) / (10 * seconds)
            targets.append(target)
    return np.array(features, np.float32), np.array(targets, np.float32), np.array(ages)


def train(features, targets, ages):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.r = nn.GRU(features.shape[1], 64)
            self.d = nn.Linear(features.shape[1] + 64, 64)
            self.o = nn.Linear(64, 6)

        def __call__(self, x):
            state = mx.concatenate((x, self.r(x)), axis=-1)
            return self.o(nn.silu(self.d(state))).reshape(*x.shape[:2], 2, 3)

    def loss(model, x, y, mask, axes):
        # Rotate and reflect complete sequences, preserving vertical motion and scalar features.
        vectors = (x[..., :30].reshape(batch, -1, 3) @ axes).reshape(batch, length, 30)
        x = mx.concatenate((vectors, x[..., 30:]), axis=-1)
        y = (y.reshape(batch, -1, 3) @ axes).reshape(y.shape)
        errors = mx.sqrt(0.0025 + mx.sum((model(x) - y) ** 2, axis=-1))
        return mx.sum(errors * mask[..., None]) / (2 * mx.sum(mask))

    mx.random.seed(0)
    rng = np.random.default_rng(0)
    model = Model()
    optimizer = optim.AdamW(learning_rate=0.005, weight_decay=0.025)
    grad = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(x, y, mask, axes):
        value, gradients = grad(model, x, y, mask, axes)
        optimizer.update(model, gradients)
        return value

    x = mx.array(features.clip(-4, 4))
    y = mx.array(np.nan_to_num(targets))
    valid = np.isfinite(targets).all(axis=(1, 2))
    batch, length = 96, 48
    starts = np.flatnonzero(ages == 0)
    ends = np.r_[starts[1:], len(ages)]
    for epoch in range(80):
        if epoch in (48, 72):
            optimizer.learning_rate *= 0.33
        # Vary the window boundaries. Mid-track windows need a short history before scoring.
        offsets = rng.integers(12, 36, len(starts))
        windows = list(zip(starts, ends))
        windows.extend((i, end) for start, end in zip(starts + offsets, ends)
                       for i in range(start, end - 12, length // 2))
        rng.shuffle(windows)
        for j in range(0, len(windows) - batch + 1, batch):
            begin, end = np.array(windows[j:j + batch]).T
            indices = begin[:, None] + np.arange(length)
            inside = indices < end[:, None]
            indices = np.minimum(indices, end[:, None] - 1)
            ready = (ages[begin, None] == 0) | (np.arange(length) >= 12)
            mask = inside & ready & valid[indices]
            if not mask.any():
                continue
            angle = rng.uniform(0, 2 * np.pi, batch)
            c, s, sign = np.cos(angle), np.sin(angle), rng.choice([-1, 1], batch)
            z = np.zeros(batch)
            axes = np.array([[c, -s * sign, z], [s, c * sign, z], [z, z, z + 1]], np.float32)
            ix = mx.array(indices.astype(np.int32))
            value = update(x[ix], y[ix], mx.array(mask), mx.array(axes.transpose(2, 0, 1)))
            mx.async_eval(state, value)
        if epoch % 10 == 9:
            print(f"Epoch {epoch + 1}, batch loss {float(value):.3f}", flush=True)

    return {key: np.array(value) for key, value in tree_flatten(model.parameters())}


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(examples, RUNS))
    weights = train(*(np.concatenate(parts) for parts in zip(*data)))
    np.savez(Path(__file__).resolve().parents[1] / "autotrack" / "forecast.npz", **weights)
