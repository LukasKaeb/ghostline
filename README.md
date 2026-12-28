# Ghostline

[![Tests](https://github.com/LukasKaeb/ghostline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LukasKaeb/ghostline/actions/workflows/ci.yml)
[Viewer guide](docs/guide.md) · [Benchmarks](docs/benchmarks.md) · [Python API](docs/guide.md#use-the-tracker-in-a-simulation)

**Can four dishes keep track of a racing drone when every one of them loses sight of it?**

Ghostline is a 3D city simulation built in Python. Four steerable sensors decide where to look, combine noisy readings into tracks and predict where each drone will be two seconds later.

![Track T-084 turns orange behind the towers. The uncertainty region grows, then shrinks when the dishes pick up the same track again.](docs/assets/ghostline.gif)

*Watch T-084 in racing city 201. For about three seconds the orange estimate drifts away from the red drone. When contact returns, the track keeps its ID. The blue diamond marks the two-second forecast.*

## Fly through the city

With [uv](https://docs.astral.sh/uv/) installed, run the desktop viewer on macOS, Linux or Windows with a WebGPU-compatible graphics driver.

```sh
git clone https://github.com/LukasKaeb/ghostline.git
cd ghostline
uv run --locked ghostline fast --seed 201
```

Press **Escape** for the overview, **P** for predictions and **4** to look through Dish 4. Around 30 seconds in, click **T-084** in the track table to follow the estimate. The clip above uses a compact display and a moving camera.

From the overview, press **F** to [see the wind across the city](docs/guide.md#inspect-flight-forces). Hover over a drone to inspect its forces without moving the camera. Press **C** for a close-up.

| [City overview](docs/assets/city.png) | [Dish 4 at the same instant](docs/assets/dish.png) |
| --- | --- |
| [![City with track estimates and four live dish cameras](docs/assets/city.png)](docs/assets/city.png) | [![Three contacts visible to the fourth dish, with one track behind a building](docs/assets/dish.png)](docs/assets/dish.png) |

For a headless demo, run `uv run --locked --no-dev python -m autotrack.demo` and open the generated `replay.html` in a browser. The [guide](docs/guide.md) covers all 13 scenarios, controls, training and the original `autotrack` Python API.

## Does steering help?

Across 24 simulated cities, the tracker matched **90.0%** of drone observations with adaptive steering and **10.2%** with a full-circle sweep. Steering improved coverage in all 24 paired runs. The sweep is a deliberately simple baseline. Each corner dish spends much of its rotation facing away from the city.

| Scenario | Coverage | IDF1 | Position RMSE | Mean error at +2 s |
| --- | ---: | ---: | ---: | ---: |
| Standard city | 90.0% | 0.933 | 4.85 m | 7.67 m |
| Low flight in a maze | 65.6% | 0.739 | 6.24 m | 9.12 m |
| Racing | 84.8% | 0.798 | 6.89 m | 21.03 m |
| Combined sensor faults | 82.9% | 0.793 | 7.93 m | 17.63 m |

Each row averages 24 runs of 70 seconds on seeds outside the training set. IDF1 measures whether the same ID stays with each drone. The maze exposes the cost of long gaps in coverage. Racing makes sudden turns especially expensive to forecast.

[See all 24 paired runs, metric definitions and reproduction commands →](docs/benchmarks.md)

## How it works

![The city feeds observations through the dishes to the tracker. Estimates guide the next scan and supply the forecast. Simulated positions go separately to the viewer and scorer.](docs/assets/architecture.svg)

1. **Choose the next scan.** Every 250 ms, the [director](autotrack/director.py) weighs the value of revisiting uncertain tracks against the chance of finding a new drone and the time it takes to turn each dish.
2. **Maintain identity.** The [tracker](autotrack/tracker.py) weighs competing explanations for missed, merged and false detections. A cubature Kalman filter combines motion models for straight flight and turns. A building blocking a scan changes how much a missed detection counts.
3. **Predict and check.** For sustained high speeds, the [forecaster](autotrack/forecast.py) blends in a recurrent model trained on separate simulations. It uses track history. It never receives flight plans, true positions or future readings. The [scorer](autotrack/session.py) checks the prediction against the original drone even if the track disappears.

## Run the checks

```sh
uv run --locked pytest
uv run --locked python -m autotrack.benchmark city --seeds 201-224
uv run --locked python -m autotrack.benchmark city --seeds 201-224 --sweep
```

[GitHub Actions](.github/workflows/ci.yml) runs the simulation tests on Python 3.11 and the offscreen viewer tests on Python 3.12 with software Vulkan. Locally, viewer tests skip if no graphics adapter is available.
