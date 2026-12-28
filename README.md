# autotrack

Finds and follows any number of moving targets in a simulation, in 2D or 3D. It fuses noisy
detections from several sensors into tracks with stable ids, decides by itself where each steerable
sensor should look next, and keeps hold of targets that disappear behind obstacles.

```sh
uv run autotrack                  # 3D simulation in its own window
uv run autotrack fast             # the same, with racing drones
uv run autotrack swarm            # the same, with one of the challenges below
uv run python -m autotrack.benchmark   # scores for every challenge
uv run python -m autotrack.demo   # 2D: prints scores, writes replay.html
uv run pytest
```

## The 3D simulation

Four dishes at the corners of a small city track drones that fly between the buildings. The drones
are simulated as real quadrotors: four rotors with lag, tilt to accelerate, drag, wind and gusts.

There are two types of drones. **Camera drones** are white and bulky and fly at 30 to 60 km/h.
**Racing drones** are red arrows and reach 140 km/h. The streak behind a drone shows its last two
seconds, so a longer streak means a faster drone. The tracker is not told which type it sees.

- **White** tracks are in reach of a dish. **Orange** tracks are hidden from every dish. Their bubble
  shows where the drone could be, and grows. When that is no longer useful to know, the track
  disappears, but the drone gets its old id back once a dish finds it again.
- **Yellow lines** connect a dish to a drone it just detected. **Orange lines** end at the building that
  is in the way.
- **Dish cameras** on the right show what each dish sees. Click one, or press `1` to `4`, to fill the
  window with it. The white outline marks the scan area and the small cross marks its centre.
  Yellow guides run from the bottom of the view to the dish's current position estimates. An
  orange guide stops at a wall. The full view labels each contact with its track ID, estimated
  distance from the dish and speed, and highlights the corresponding row in the track table.
  Under **Display**, **Beams** controls the scan area and **Sight lines** controls the guides.

Drag to orbit, right-drag to pan, scroll to zoom, and click a track in the table to follow it. `c`
flies right behind a drone, and on to the next one when pressed again. `n` adds a drone the tracker
knows nothing about, space pauses, `r` restarts, Escape returns to the overview.

The **Settings** tab chooses the challenge, the types and number of drones, the buildings, the dishes,
the wind and the city. The **Display** tab shows or hides things and changes how fast time passes.

### Predictive tracking

Press `p` or switch on **Display → Predictions**. The dish view shows forecasts for its own contacts.
Click a track in the table to isolate its forecast, even when switching to a dish camera. Escape
returns to all tracks.

- The dashed blue line shows where the tracker expects the drone to go. The dot marks one second
  ahead and the diamond marks two. The blue ellipse shows the projected two-sigma uncertainty at
  the diamond. Hide it with **Uncertainty**.
- The yellow beam follows the current track between scans. It fades over 0.75 seconds after the last
  contact and stops at the first building. **Sight lines** hides these beams.
- **Mean error** averages the distance from each two-second forecast to the actual position of the
  drone matched when the forecast was made. Following a track shows its latest error instead. A dash
  means there is no matched forecast due yet.

The viewer starts with the tracker's straight-flight and turning models. When the estimated speed
exceeds 16 m/s on consecutive scans, it blends in a forecast learned from simulated flights. The
blend reaches full strength at 20 m/s. Each track keeps its own history of estimates, uncertainty
and missed contacts. A new track starts fresh even if it inherits a previous track's number.

The forecast only affects the display. The ellipse still uses the tracker's motion model. The
predictor reads sensor-derived estimates relative to the city centre. It has no flight plans.
Actual positions supply training labels in separate simulations and score forecasts after two
seconds. Unannounced turns can still cause large errors.

The bundled weights in `autotrack/forecast.npz` run with NumPy and SciPy. To refit them on Apple
silicon, run `uv run --with mlx==0.33.0 python scripts/train_forecast.py`. The script replaces the
weights after training on 79 simulations. Use separate cities for evaluation.

Run `uv run python -m autotrack.benchmark fast --seeds 201-224` to check the two-second mean error
in metres (`2s MAE m`) averaged across 24 cities outside the training set.

The window is drawn on the GPU with [pygfx](https://pygfx.org) (Metal, Vulkan or DirectX 12). The
tracker itself needs only NumPy and SciPy. The window's packages are in the `viewer` extra.

## Use it in your simulation

```python
import numpy as np
from autotrack import AngularSensor, Director, Kinematic, Tracker, TrackingSystem

bounds = [[0, 0], [1000, 1000]]
sensors = [AngularSensor((0, 0), max_range=1500, fov=np.radians(30), angle_sigma=0.01,
                         range_sigma=3, slew_rate=np.radians(90))]
system = TrackingSystem(Tracker(Kinematic(dims=2, agility=3), lost_sigma=60), sensors, Director(bounds))

while running:
    world.advance(dt)
    for track in system.step(world.time, scan):
        print(track.id, track.position, track.velocity, track.position_sigma)
```

You write `scan(sensor)`. It returns one row per detection, in the format of `sensor.measure`
(here `[range, azimuth]`), or an empty list. `autotrack/sim.py` has a working example. Without
steerable sensors, call `tracker.update(time, sensor, detections)` directly.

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

## Challenges

Each one reproduces a reason why tracking is hard. The tracker has one configuration for all and is
never told which one it faces.

| Name | Problem | What helps |
| --- | --- | --- |
| `city`, `maze` | Buildings hide the drones, in `maze` 40% of the time | Empty views say where a drone is not. Ids are remembered after the position is lost, and return if the drone could have got there unseen. |
| `crossing`, `swarm` | Drones so close that a dish sees two as one | One detection may show several tracks, and all explanations of a scan are weighed. |
| `evasive` | Hard turns | Two motion models side by side |
| `fast` | Only racing drones: up to 40 m/s (140 km/h), and turns at 1.4 g | The faster a drone has flown, the harder the turns the tracker expects from it. |
| `crowd` | Twenty drones for four narrow beams | Dishes go where a look tells most. |
| `clutter`, `weak` | Ten times the false alarms, or half of the drones missed | Both rates are learned for each sensor. |
| `glint` | Every seventh reading is far off | Readings that do not fit are ignored. |
| `misaligned` | Each dish points slightly wrong | Dishes that see the same drone are compared, and corrected. |
| `outage` | Dishes fail without saying so | A dish that is silent where it should see something is no longer believed. |
| `storm` | A bit of everything | |

The tracker writes what it learns to the `Sensor` objects. If your simulation reads its own settings
from them, give it a copy.

## Parts

- `filter.py`: motion models and cubature Kalman filter
- `sensors.py`: position sensor, steerable range/angle sensor, passive camera. Subclass `Sensor` for others.
- `tracker.py`: updates tracks with detections; starts, confirms and drops tracks
- `association.py`: how likely each detection shows which track, or several that are too close to tell apart
- `calibration.py`: finds out how far each sensor is off
- `director.py`: aims the sensors
- `sim.py`, `metrics.py`: reference simulation and scoring
- `obstacles.py`: line of sight past buildings
- `flight.py`, `city.py`: quadrotor physics and the 3D scenario
- `session.py`, `viewer.py`, `models.py`: runs the 3D scenario and draws it
- `benchmark.py`: scores for every challenge
- `demo.py`: the 2D scenario and its replay
