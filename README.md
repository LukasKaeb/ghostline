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

For a headless demo, run `uv run --locked --no-dev python -m autotrack.demo` and open the generated `replay.html` in a browser. The [guide](docs/guide.md) covers all 15 scenarios, controls, training and the original `autotrack` Python API.

## Does steering help?

Across 24 simulated cities, the tracker matched **90.0%** of drone observations with adaptive steering and **10.2%** with a full-circle sweep. Steering improved coverage in all 24 paired runs. The sweep is a deliberately simple baseline. Each corner dish spends much of its rotation facing away from the city.

| Scenario | Coverage | IDF1 | Position RMSE | Mean error at +2 s |
| --- | ---: | ---: | ---: | ---: |
| Standard city | 90.0% | 0.933 | 4.85 m | 5.79 m |
| Low flight in a maze | 65.6% | 0.739 | 6.24 m | 6.87 m |
| Racing | 85.0% | 0.823 | 6.89 m | 19.73 m |
| Combined sensor faults | 82.9% | 0.791 | 7.93 m | 15.68 m |

Each row averages 24 runs of 70 seconds on seeds outside the training set. IDF1 measures whether the same ID stays with each drone. The maze exposes the cost of long gaps in coverage. Racing makes sudden turns especially expensive to forecast.

[See all 24 paired runs, metric definitions and reproduction commands →](docs/benchmarks.md)

## Where should the dishes stand?

At the corners, the four dishes miss much of the city. In the low maze, buildings hide **39%** of the airspace from all of them. A small [planner](autotrack/placement.py) reads the building map and picks better places along the edge. That leaves **3%** hidden.

![Two maps of the same maze. With corner dishes 43% of the airspace is hidden, with planned positions 3%. Lost IDs in 24 flights each fall from 22 to 0 in the maze, 57 to 2 in racing, 66 to 7 with combined faults and 7 to 0 in the standard city.](docs/assets/placement.svg)

| Scenario | Coverage | IDF1 | Position RMSE | Mean error at +2 s |
| --- | ---: | ---: | ---: | ---: |
| Standard city | 90.0% → 93.3% | 0.933 → 0.964 | 4.85 → 3.05 m | 5.79 → 4.57 m |
| Low flight in a maze | 65.6% → 91.6% | 0.739 → 0.953 | 6.24 → 3.73 m | 6.87 → 5.20 m |
| Racing | 85.0% → 95.1% | 0.823 → 0.971 | 6.89 → 4.37 m | 19.73 → 16.14 m |
| Combined sensor faults | 82.9% → 91.4% | 0.791 → 0.889 | 7.93 → 5.50 m | 15.68 → 13.15 m |

The drones fly the same routes and the hardware stays the same. Try it with `uv run --locked ghostline maze --seed 201 --placed`. All other results on this page use the corner dishes.

## Where will it be in two seconds?

A small recurrent network corrects the motion model's forecast. It now knows where the buildings stand, works at every speed and learned from 1,239 simulated flights. Before, it learned from 79 and only helped with fast drones. The new forecast was closer in **all 96 paired runs**.

![Left: a maze flight from above. The new forecasts land closer to the real path through a turn. Right: mean error fell from 7.7 to 5.8 m in the standard city, 9.1 to 6.9 m in the maze, 17.6 to 15.7 m with combined faults and 21.0 to 19.8 m in racing.](docs/assets/forecast.svg)

The forecast also keeps **three possible paths** open, each with a probability. Regions meant to hold 90% of the drones held 87% to 93%, depending on the scenario. The old ellipse held 81% to 96%.

Racing gains the least. Its forecasts suffer most from uncertainty about the drone's current position and speed.

## Is that the same drone?

A racing drone can vanish behind a building and come out somewhere else seconds later. A second small network learned from simulated flights where fast drones turn up again, given their last speed and the buildings around them. The tracker uses it to decide whether a new track continues a lost one. Racing drones now keep their ID after **161 of 218** such gaps, up from 143. Slower drones still rely on the motion model, because the network did not help them.

## Friend or intruder?

In guard mode, six intruders fly at one building while friendly drones cross the same sky. A dish can ask a drone to identify itself, but it misses a scan to do so. The answers are not proof: some friends have a broken transponder, and many intruders fake a valid reply. The system combines the answers with the flight path. Once it calls a drone a threat, that drone is taken out.

![City 805. Friends are blue, unknown drones yellow. Dish 3 has just asked T-112 and got a wrong answer, so the drone was removed two seconds before the building.](docs/assets/guard.png)

How sure it must be depends on the time left. Far from the building it takes 99%. Just before a drone arrives, 73% is enough. In 50 cities that played no part in the tuning, **293 of 300 intruders** were stopped and nine friends were removed by mistake.

![Of 300 intruders, questions and flight path together stopped 293 and removed 9 friends. Flight path only: 291 and 32. Questions only: 128 and 0.](docs/assets/guard.svg)

Try it with `uv run --locked ghostline guard --seed 805`.

## Who is flying to the prison?

Drones around prisons are a real problem: England and Wales counted [1,712 drone incidents](https://www.gov.uk/government/statistics/hmpps-annual-digest-april-2024-to-march-2025/hmpps-annual-digest-2024-to-2025--2) in the year to March 2025. In prison mode, the prison stands in the middle of a dense city at night. Four smugglers carry parcels to the cell windows, while six harmless drones fly nearby. They all fly through the streets, vanish behind towers and railways and come out somewhere else: on the way in, no dish can see a smuggler for about 44% of the time. The dishes have to find the smugglers and have them taken out before they reach the wall.

![Prison 11 in the city at night. Three smugglers have been removed 217, 19 and 84 m before the wall, and red rings mark where they were first seen. A dish just got a wrong answer from the third.](docs/assets/prison.png)

As in guard mode, the system asks drones who they are and watches where they fly. A drone that can no longer stop before the wall is removed whatever it answers. In 50 nights that played no part in the tuning, it stopped **all 200 smugglers, 172 of them before the wall**, and 46 m away from it on average. It removed 5 of 300 harmless drones by mistake.

![Of 200 smugglers, questions and flight path stopped 172 before the wall, 46 m away on average. Flight path only: 168, at 13 m. Questions only: 80, and 92 parcels were delivered.](docs/assets/prison.svg)

The simulation is kinder than reality: harmless pilots here never cross the wall. Try it with `uv run --locked ghostline prison --seed 11`.

## How it works

![The city feeds observations through the dishes to the tracker. Estimates guide the next scan and supply the forecast. Simulated positions go separately to the viewer and scorer.](docs/assets/architecture.svg)

1. **Choose the next scan.** Every 250 ms, the [director](autotrack/director.py) weighs the value of revisiting uncertain tracks against the chance of finding a new drone and the time it takes to turn each dish.
2. **Maintain identity.** The [tracker](autotrack/tracker.py) weighs competing explanations for missed, merged and false detections. A cubature Kalman filter combines motion models for straight flight and turns. A building blocking a scan changes how much a missed detection counts.
3. **Predict and check.** The [forecaster](autotrack/forecast.py) corrects the motion model with a recurrent network trained on separate simulations. It uses track history and the map of buildings. It never receives flight plans, true positions or future readings. The [scorer](autotrack/session.py) checks the prediction against the original drone even if the track disappears.

## Run the checks

```sh
uv run --locked pytest
uv run --locked python -m autotrack.benchmark city --seeds 201-224
uv run --locked python -m autotrack.benchmark city --seeds 201-224 --sweep
```

[GitHub Actions](.github/workflows/ci.yml) runs the simulation tests on Python 3.11 and the offscreen viewer tests on Python 3.12 with software Vulkan. Locally, viewer tests skip if no graphics adapter is available.
