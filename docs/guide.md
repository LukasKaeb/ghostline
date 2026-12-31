# Ghostline field guide

[Overview](../README.md) · [Benchmark methods and data](benchmarks.md) · [Tracking API](#use-the-tracker-in-a-simulation)

## Try a flight

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/).

```sh
uv run --locked ghostline
uv run --locked ghostline fast --seed 201
uv run --locked ghostline swarm
```

The desktop viewer uses [pygfx](https://pygfx.org) through WebGPU. It needs a windowing system and a compatible graphics backend such as Metal, Vulkan or DirectX 12. The underlying tracker runs with NumPy and SciPy. To run without a display, generate a 2D replay and open the resulting HTML file in a browser.

```sh
uv run --locked --no-dev python -m autotrack.demo --seed 0 --out replay.html
```

The replay compares a rotating sweep with autonomous steering and draws the autonomous run. Drag the time slider to inspect any scan. The [original demo video](../showcase.mp4) records an earlier version of the desktop interface under its previous name, Autotrack.

## Read the viewer

![City overview with the live track table and the four dish cameras](assets/city.png)

Four dishes sit at the corners of a one-kilometre square. With `--placed` or **Settings → Best dish positions**, they stand [where they see the most](benchmarks.md#what-better-dish-positions-add). The flight model integrates thrust, rotor lag, attitude, drag and gusts every 10 milliseconds. Each dish takes a scan every quarter second.

The white camera drones cruise at roughly 30–60 km/h. Red racing drones can reach 140 km/h. Their streaks cover two seconds of flight. The tracker estimates velocity without knowing the drone type. Turn off **True drones** under **Display** to see how much the system can infer from scans alone.

| Control | Effect |
| --- | --- |
| Drag, right-drag, scroll | Orbit, pan and zoom |
| Click a track row | Follow the estimate and isolate its forecast |
| `C` | Fly behind a simulated drone. Press again to cycle. |
| `F` | Show wind and forces in the overview, or inspect rotor loads in chase view |
| `1`–`4` or click a thumbnail | Look through a dish |
| `P` | Toggle forecasts |
| Space | Pause or resume |
| `N` | Add a drone without telling the tracker |
| `R` | Restart the current scenario |
| Escape | Return to the overview |

Use **Settings** to choose the scenario, drone mix, city seed, obstacles, dishes and wind. **Display** controls overlays and playback speed.

A white marker shows a track estimate. It turns orange when the tracker believes every dish is blocked. The uncertainty region grows during a gap. If uncertainty gets too large, the estimate disappears from the table. The tracker can restore the old ID when later detections strongly favour the same drone.

### Look through a dish

![Dish 4 with three active contacts, their forecast ellipses and one blocked track](assets/dish.png)

These two screenshots show the same instant, 30 seconds into racing city 201. Dish 4 sees T-008, T-006 and T-084. T-001 is behind a building. The highlighted rows show which estimates came from this dish's latest scan.

The white outline marks the scan area and the cross marks its centre. Yellow guides run from the bottom of the view to the estimated position of each contact. An orange guide stops at the wall. Labels show estimated range and speed. Under **Display**, **Beams** controls the outline and **Sight lines** controls the guides.

### Inspect flight forces

Press Escape for the city overview, then `F` or **Display → Physics** with **True drones** enabled. You can still orbit, pan and zoom. Hover over a visible drone to move the arrows to it. The selection stays with that drone until it leaves view or you point at another one. Press Space to freeze a turn or `F` to restore the tracking overlays.

| [Spectator view](assets/wind.png) | [Chase view](assets/physics.png) |
| --- | --- |
| [![Blue streaks cross the city. Four arrows meet at Racer 6.](assets/wind.png)](assets/wind.png) | [![Racer 1 banking at 41 degrees. Thrust tilts with the drone while weight points down.](assets/physics.png)](assets/physics.png) |

Blue streaks move downwind across the city at eight times the simulated speed for visibility. The blue arrow shows the **local wind** at the selected drone, including gusts. The strip reports actual speeds in metres per second.

The **Wind** slider sets the eastward component. The simulation also adds a northward component of 37.5% of that value, so the default setting of 4 m/s gives a city wind speed of 4.3 m/s. Setting it to zero stops the streaks, though individual drones can still experience gusts.

Three forces share one scale. Mint shows total rotor thrust, amber shows drag relative to the surrounding air and violet shows weight. A force pointing towards the camera looks shorter, and very short arrows disappear. The strip gives the full magnitudes in newtons.

Press `C` to chase the selected drone, then `C` again to cycle. The four rings show how much of each rotor's available thrust is in use, with the nose pointing up in the diagram. Wider windows also show tilt and local wind speed. The viewer samples flight data with each pose every 50 ms. Steering, tracking and forecasting never receive these samples.

### Follow a prediction

Press `P` or enable **Display → Predictions**. The blue dot marks one second ahead and the diamond marks two. Together they are the best single guess. The ellipses show up to three regions where the drone may be instead after two seconds. A stronger colour means a higher probability. Follow a track to see the probability of each path. **Display → Uncertainty** hides the regions. The yellow guide fades over 0.75 seconds after the last contact.

**Mean error** averages the distance from each two-second forecast to the actual position of the drone matched at forecast time. Selecting a track replaces the mean with its latest error. A dash means no matched forecast is due. A dish view shows predictions for its own contacts unless you select a particular track.

### What the forecast can use

The forecast starts from the tracker's position and velocity. A recurrent network adds a learned offset at every speed. It also describes three possible paths, each with a probability and its own uncertainty. A fresh track starts with empty history even if it recovers an old ID.

The [predictor](../autotrack/forecast.py) uses sensor-derived estimates, their uncertainty and contact history, the motion model's own prediction, and the distances to nearby buildings and to the edge of the flight area. The tracker has the same map. Flight plans, true positions and future observations stay out of inference. Only the overlay changes. Steering and tracking do not use this forecast.

The [bundled weights](../autotrack/forecast.npz) run on the CPU. To refit them, simulate flights first and then train with PyTorch, on a graphics card if there is one. The last command **overwrites the weights** unless you add `--out`.

```sh
uv run python scripts/forecast_data.py flights --runs 1240
uv run python scripts/forecast_data.py checks --first 500 --modes fast city maze storm --runs 96
uv run --with torch python scripts/train_forecast.py flights checks
```

The simulated flights take a few hours of processor time. An interrupted call continues where it stopped.

### How a lost ID returns

A drone that was hidden for long starts a new track when it reappears. Once that track is confirmed, the tracker compares two explanations: a lost drone came here unseen, or a new one turned up. For drones that have flown at least 22 m/s, a [second network](../autotrack/returns.py) says how likely the first one is. It sees the last estimate, the length of the gap, the top speed and a map of the buildings within 200 m. The tracker also checks that the dishes would not have seen the drone on the way.

This command simulates the flights and refits the weights. It also **overwrites them** unless you add `--out`.

```sh
uv run --with torch python scripts/train_returns.py returns
```

### Guard a building

```sh
uv run --locked ghostline guard --seed 805
```

The outlined building is protected. An intruder that comes within 40 m of it has got through. The dishes always stand at their best positions here.

| Colour | Meaning |
| --- | --- |
| Blue circle | Friend |
| Yellow brackets | Unknown |
| Red cross | A threat that was just removed |
| Small red diamond | An intruder in truth. The system does not know this. Turn off **True drones** to hide it. |

Dashes run from a dish to the drone it asks. The answer stands next to the track for two seconds:

- **Valid**: most friends, but also most answers of an impostor.
- **Wrong**: only an impostor gives this away.
- **Silent**: a broken transponder, an intruder without one, or a missed question.

The table lists the probability that a drone is hostile and when it could arrive. A track can stay unknown at 95% while it is far away, because there is still time to ask again. Only a drone that a dish sees at that moment can be removed. The list at the top left marks a removed friend as **MISTAKE** and an intruder that got through as **BREACH**.

### Watch a prison in the city

```sh
uv run --locked ghostline prison --seed 861
```

The prison stands in the middle of a city of about 750 boxes: stepped towers, courtyards, walkways between the towers, cranes, trees, two elevated railways and an expressway. Drones fly through the streets, so they disappear behind one building and come out behind another.

Four smugglers bring parcels to the cell windows. Six others deliver near the wall or take pictures of it. The dishes stand inside the wall, and a benchmark run lasts 140 seconds.

It works like [guard mode](#guard-a-building): dashes run from a dish to the drone it asks, and the table shows the last answer. A drone is removed in one of two cases:

- Its answers and its course together make it 96% likely to be a smuggler.
- It is over the wall, or flies so fast that it can no longer stop before it. Then its answers do not matter.

The prison's own patrol drone reports its position. The system never shoots within 30 m of it.

Wings light up yellow when an unknown drone may be flying to them. Red rings mark where stopped smugglers were first seen. In the streets that is often far from where they took off. The list at the top left says how far from the wall each one was removed. It marks a removed harmless drone as **MISTAKE** and a parcel at a window as **DELIVERED**.

## Challenges

Pass a scenario name to `uv run ghostline` or choose one in **Settings**. The tracker uses the same initial configuration across all scenarios.

| Scenario | What changes | How the tracker responds |
| --- | --- | --- |
| `city`, `maze` | Towers block sight lines. In the maze, drones fly lower among more buildings. | Empty scans rule out parts of the visible area. Blocked areas remain plausible. |
| `crossing`, `swarm` | Several drones can produce a single return. | Association weighs explanations that include groups of tracks. |
| `evasive` | Frequent sharp turns | The motion model switches between cruising and turning. |
| `fast` | Racing drones fly up to 40 m/s and turn at up to 1.4 g. | Higher observed speeds allow for harder turns. |
| `crowd` | Twenty drones share four dishes. | The director prioritises scans by expected information gain and slew time. |
| `clutter`, `weak` | Ten times as many false alarms, or roughly half the detections missed | The tracker learns each sensor's false alarm and detection rates. |
| `glint` | About 15% of readings have larger errors. | Unlikely measurements carry less weight. |
| `misaligned` | Each dish has a fixed pointing error. | The tracker compares observations across dishes to estimate biases. |
| `outage` | Dishes go silent without notice. | The tracker reduces trust in sensors that miss expected contacts. |
| `storm` | Crossings, clutter, bias, outliers, missed detections and an outage coincide. | Several failure modes test the same tracker at once. |
| `guard` | Six intruders head for one building among friendly drones. | The dishes [ask drones to identify themselves](#guard-a-building) and watch where they fly. |
| `prison` | Four drones bring parcels to a prison through the streets of a dense city at night. Others only pass by. Drones close to the ground or a wall are detected 40% less often. | The dishes ask who they are, compare each course with all the places it could lead to, and [remove smugglers before the wall](#watch-a-prison-in-the-city). |

## Use the tracker in a simulation

Ghostline keeps the `autotrack` Python namespace and command alias for compatibility. This example runs 10 seconds of the 3D city without starting the viewer.

```python
from autotrack.city import DT, build_city

world, system = build_city(seed=201, challenge="city")
for _ in range(round(10 / DT)):
    world.advance(DT)
    tracks = system.step(world.time, world.scan)

for track in tracks:
    print(track.id, track.position, track.velocity, track.position_sigma)
```

To bring your own simulation, supply a callback taking a sensor and returning one row per detection in the format of `sensor.measure`. A 2D angular sensor returns range and azimuth. A 3D one adds elevation. An empty list means no detection. Without steerable sensors, call `tracker.update(time, sensor, detections)` directly. Keep separate copies of the simulated sensor parameters because the tracker updates its estimates on the `Sensor` objects.

See [the 2D setup](../autotrack/demo.py) for a complete example using `TrackingSystem`, `Director`, `Tracker` and `AngularSensor`.

## Settings that matter

| Setting | Meaning |
| --- | --- |
| `Kinematic.agility` | How hard targets manoeuvre. Too low loses turning targets, too high makes tracks noisier. |
| `Kinematic.prior_sigmas` | Typical speed. `Wandering` expects harder turns from targets that fly faster than that. Add a second value, the typical acceleration, for a constant-acceleration model. This and `agility` also take one value per axis, for targets that climb slowly. |
| `Wandering` instead of `Kinematic` | For targets that turn often and may be hidden for long. Speed stays bounded while unseen. |
| `Switching(straight, turning)` | Runs two of these models side by side, for targets that mostly keep their course and turn now and then. Smooth in straight flight, quick in turns. |
| `AngularSensor.obstacles` | The boxes that block the view. The tracker must know them to tell "hidden" from "gone". |
| `Tracker.lost_sigma` | Position uncertainty up to which an unseen track is reported. Its id is remembered for longer. |
| `Sensor.pd`, `false_alarms`, sigmas | What the sensors should be like. The tracker finds out by itself how they really behave. |
| `Sensor.resolution` | Targets closer than this many sigmas in every component show up as one detection. A rough guess is enough. |
| `Director.search_weight`, `priority` | Balance between finding new targets and refining known ones, and between tracks. |

## Source map

| Modules | Responsibility |
| --- | --- |
| [Flight](../autotrack/flight.py), [city](../autotrack/city.py), [simulation](../autotrack/sim.py) | Physics, scenarios and synthetic observations |
| [Sensors](../autotrack/sensors.py), [obstacles](../autotrack/obstacles.py), [calibration](../autotrack/calibration.py) | Measurement models, visibility and bias estimation |
| [Filter](../autotrack/filter.py), [association](../autotrack/association.py), [tracker](../autotrack/tracker.py) | Cubature Kalman filter, competing assignments and track lifecycle |
| [System](../autotrack/system.py), [director](../autotrack/director.py) | Scan loop and sensor steering |
| [Placement](../autotrack/placement.py) | Where the dishes stand |
| [Returns](../autotrack/returns.py) | Where fast drones turn up again after a gap |
| [Guard](../autotrack/guard.py) | Transponders, identification, removals and their scores |
| [Prison](../autotrack/prison.py) | Missions, reading a drone's destination, removals and their scores |
| [Forecast](../autotrack/forecast.py), [session](../autotrack/session.py) | Per-track inference, delayed evaluation and snapshots |
| [Viewer](../autotrack/viewer.py), [models](../autotrack/models.py) | Cameras, controls and 3D geometry |
| [Metrics](../autotrack/metrics.py), [benchmark](../autotrack/benchmark.py) | Matching, scoring and reproducible scenario runs |
