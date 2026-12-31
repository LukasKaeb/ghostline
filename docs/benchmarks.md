# Tracking benchmarks

[Ghostline](../README.md) · [Raw scores](results/director.csv) · [Sweep baseline](results/sweep.csv) · [Planned positions](results/placed.csv) · [Guard mode](results/guard.csv) · [Prison](results/prison.csv) · [Metric definitions](../autotrack/metrics.py)

## What changes when the dishes choose where to look?

Each dish has a 30° field of view and can turn at up to 90° per second. A rotating sweep can miss a drone simply because it is looking down the wrong street. The [director](../autotrack/director.py) compares the expected information gain from revisiting a track with the chance of finding a new drone. It accounts for the time to turn and the areas the other dishes plan to cover.

![Coverage for the director and the rotating sweep on 24 paired city seeds](assets/coverage.svg)

The director averaged **90.0% coverage**, compared with **10.2%** for the sweep. The difference was positive on every seed, ranging from 67.7 to 91.5 percentage points. Matched position RMSE also fell from 14.37 m to 4.85 m.

The [sweep](../autotrack/demo.py) rotates all four dishes in azimuth at maximum speed and alternates between two elevations on successive revolutions. The two policies use the same tracker, sensor specifications, buildings, weather and flight paths for each city seed. Random draws for scans are separate from the flight simulation. Different pointing directions naturally produce different observations.

This baseline makes a full turn every four seconds. The dishes sit at the city corners, so much of each revolution looks outside the flight area. The comparison measures the advantage over that particular scanning pattern. A sweep restricted to the city sector would be a stronger baseline.

## Challenge results

Each row averages 24 runs. Each run lasts 70 simulated seconds with 280 scans per dish. The **same ID** column counts individual occlusion episodes, summed across cities.

| Scenario | Coverage | IDF1 | Position RMSE | 2 s mean error | Forecasts scored | Same ID after cover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard city | 90.0% | 0.933 | 4.85 m | 5.79 m | 42,286 | 83 / 90 |
| Low flight in a maze | 65.6% | 0.739 | 6.24 m | 6.87 m | 30,799 | 76 / 98 |
| Racing | 85.0% | 0.823 | 6.89 m | 19.73 m | 39,913 | 161 / 218 |
| Combined faults | 82.9% | 0.791 | 7.93 m | 15.68 m | 49,663 | 40 / 106 |

The maze hides enough drones that the tracker has fewer matches to forecast from. Its 6.87 m forecast error describes only those matches. Racing produces more matches but larger errors when a drone turns unexpectedly. In the combined faults scenario, the tracker can often estimate a position while losing the identity of the drone behind it.

### What the learned forecast adds

![Forecast errors before and after, for one maze flight and as the mean of 24 cities per scenario](assets/forecast.svg)

Both versions received identical tracks, from before the tracker learned where drones return, so only the forecast differs. The mean error fell by 25% in the standard city and in the maze, 11% with combined faults and 6% in racing. The flight on the left is maze city 203, drone 1. It was picked because its gain is close to the maze average, and it shows one forecast per second.

The forecast also states where else the drone may be. The first version of the map-aware network still used the motion model's ellipse. The current one predicts three paths with probabilities. This table shows how many drones ended up inside the stated regions, on the same tracks:

| Scenario | 90% region, ellipse | 90% region, paths | 50% region, ellipse | 50% region, paths |
| --- | ---: | ---: | ---: | ---: |
| Standard city | 96% | 93% | 88% | 53% |
| Low flight in a maze | 96% | 93% | 89% | 52% |
| Racing | 81% | 87% | 59% | 48% |
| Combined faults | 85% | 88% | 54% | 47% |

The ellipse was far too wide in calm flight and too narrow in racing. The paths gave the real positions a higher average log likelihood in all 96 runs.

### What the learned returns add

When a new track is confirmed, the tracker asks whether it continues a lost one. A [network](../autotrack/returns.py) now judges how likely a fast drone is to turn up there after such a gap. It replaces the motion model's answer for drones that have flown at least 22 m/s.

The first version judged every drone. On seeds 201–224 it helped in racing, but lost 28 IDs in the maze instead of 22. The speed limit was chosen after that result, so these seeds no longer test it independently. Both trackers therefore also flew cities that had played no part before:

| Scenario | Seeds | IDs lost before | IDs lost now | IDF1 before | IDF1 now |
| --- | --- | ---: | ---: | ---: | ---: |
| Racing | 225–248 | 98 / 219 | 84 / 218 | 0.749 | 0.764 |
| Combined faults | 225–248 | 70 / 118 | 71 / 118 | 0.741 | 0.741 |
| Standard city, maze | 225–248 | 30 / 157 | 30 / 157 | unchanged | unchanged |
| The nine other scenarios | 225–236 | 105 / 400 | 105 / 400 | unchanged | unchanged |

On seeds 201–224 the racing IDF1 rose in 17 cities and fell in one. With combined faults it slipped from 0.793 to 0.791.

### What better dish positions add

![Hidden airspace in one maze with corner dishes and with planned positions, and lost IDs for both](assets/placement.svg)

The [planner](../autotrack/placement.py) tests 80 sites along the edge of the city, 50 m apart and 35 m high. It takes the one that sees the most of the flight area, then the one that adds the most to it, and so on. A second view of the same place counts for less, and the dishes stay at least 200 m apart. It only uses the building map and the flight area, and takes about half a second. Steering and tracking stay the same.

Error is the `error` column of the CSV. It includes misses and false tracks.

| Scenario | Flights | Coverage | IDF1 | Error | Flights with lower error | Lost IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard city | 24 | 90.0% → 93.3% | 0.933 → 0.964 | 4.94 → 3.41 m | 20 / 24 | 7 → 0 |
| Low flight in a maze | 24 | 65.6% → 91.6% | 0.739 → 0.953 | 8.27 → 4.02 m | 24 / 24 | 22 → 0 |
| Racing | 24 | 85.0% → 95.1% | 0.823 → 0.971 | 7.48 → 4.22 m | 24 / 24 | 57 → 2 |
| Combined faults | 24 | 82.9% → 91.4% | 0.791 → 0.889 | 8.79 → 5.71 m | 22 / 24 | 66 → 7 |
| Crossing pairs | 12 | 86.9% → 97.8% | 0.878 → 0.981 | 5.60 → 3.00 m | 12 / 12 | 28 → 0 |
| Swarm | 12 | 87.1% → 96.2% | 0.859 → 0.940 | 5.88 → 2.90 m | 12 / 12 | 46 → 4 |
| Dodging drones | 12 | 80.0% → 94.5% | 0.848 → 0.971 | 7.05 → 3.90 m | 12 / 12 | 11 → 0 |
| Twenty drones | 12 | 88.5% → 94.5% | 0.919 → 0.971 | 5.13 → 3.56 m | 11 / 12 | 17 → 0 |
| Ten times the false alarms | 12 | 85.6% → 93.4% | 0.882 → 0.965 | 6.06 → 3.74 m | 10 / 12 | 12 → 0 |
| Weak dishes | 12 | 81.5% → 89.1% | 0.869 → 0.941 | 7.00 → 4.80 m | 11 / 12 | 14 → 1 |
| Outlier readings | 12 | 86.5% → 94.8% | 0.882 → 0.967 | 6.04 → 3.74 m | 11 / 12 | 10 → 0 |
| Misaligned dishes | 12 | 86.0% → 94.9% | 0.905 → 0.973 | 6.66 → 3.62 m | 11 / 12 | 6 → 0 |
| Dish outages | 12 | 81.6% → 92.1% | 0.866 → 0.957 | 6.65 → 4.12 m | 10 / 12 | 10 → 1 |
| **All** | 204 | | | | 190 / 204 | **306 → 15** |

An ID can only get lost behind a building if the drone was hidden from every dish. That happened 963 times with the corner dishes and 98 times with the planned ones. Fewer hidden drones explain most of the gain. Of the drones that were hidden, 32% and 15% lost their ID.

Not every flight improves. 14 of 204 had a higher error, the worst being combined faults city 204, from 5.0 to 9.2 m. The sites were developed on seeds 720–727.

In three of the worse city flights, one drone stayed in clear sight for a long time while the dishes looked elsewhere. The planner only considers what a dish can see, not how often it looks there. Forcing one dish onto each side helped in those flights, but not on 64 development flights.

We also tried to improve where the dishes look. Even dishes that see in all directions at once would only raise coverage from 71% to 78% in the maze and from 89% to 93% in racing. Five other planners and a test that always knew the best of six in advance gained little, so the steering stays as it is.

### Who gets through in guard mode

Six intruders fly at one building in each city, among friendly drones. 10% of the friends have a broken transponder. 55% of the intruders fake one, and it gives a wrong answer 12% of the time. Each question costs one dish one scan.

| What the system may use | Intruders stopped | Got through | Friends removed | Mean warning | Cities without a mistake |
| --- | ---: | ---: | ---: | ---: | ---: |
| Questions and flight path | 293 / 300 | 7 | 9 | 9.3 s | 37 / 50 |
| Flight path only | 291 / 300 | 9 | 32 | 3.7 s | 20 / 50 |
| Questions only | 128 / 300 | 172 | 0 | 14.3 s | 0 / 50 |

"Questions only" also stops steering the dishes towards suspicious drones, and it always needs 96% certainty. The mean warning is the time a stopped intruder would still have needed.

An earlier version always needed 96% certainty. An intruder first seen close to the building could never reach that. On seeds 850–899, which had no part in choosing the new limits, the change cut breaches from 20 to 7 and removed friends from 10 to 8. The price is a shorter mean warning, 9.6 s instead of 14.9 s, because the system now waits longer for proof about distant drones.

The table uses seeds 325–374, which were run once after everything was fixed. The system knows how often transponders fail or lie in this simulation. Real rates would have to be measured first.

### Who gets to the prison

Four smugglers and six harmless drones per night in the middle of a city, 140 simulated seconds, seeds 2000–2049. They were run once after everything was fixed. Transponders fail and lie as often as in guard mode.

| What the system may use | Stopped before the wall | Stopped over the prison | Delivered | Harmless removed | Mean distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Questions and flight path | 172 / 200 | 28 | 0 | 5 / 300 | 46 m |
| Flight path only | 168 / 200 | 32 | 0 | 1 / 300 | 13 m |
| Questions only | 80 / 200 | 28 | 92 | 1 / 300 | 113 m |

The mean distance is from the wall. It counts the stopped smugglers, and one that was stopped over the prison counts as 0 m. The flight path includes the last resort: a drone that is over the wall, or can no longer brake before it, is removed. That rule makes sure that no smuggler gets to a window. The questions make it earlier, but they cost a few more harmless drones.

The city makes this hard. On seeds 100–139, no dish could see a smuggler for 44% of its way in, in 4 to 5 gaps of at least a second. Half of the gaps last longer than 2.75 s and one in ten longer than 14 s. In the test, the tracker kept the ID through 338 gaps and lost it in 209. Before, the prison stood in open country, and 199 of 200 smugglers were stopped before the wall, 110 m away on average.

With the tracking and the rules of the open country, the system removed 146 of 180 harmless drones in this city (seeds 140–169). With the present ones it removed none there, but it stopped 106 smugglers before the wall instead of 110.

This is still easier than reality. Harmless drones never cross the wall here, so a hobby pilot who strays over a real prison would be removed too. Echoes from walls are only modelled as 40% fewer detections within 12 m of the ground or a wall. The system also knows the map, and how often transponders fail or lie in this simulation.

### How to read the scores

- **Coverage** is the fraction of simulated drone observations matched to a confirmed track. At each scan, [the scorer](../autotrack/metrics.py) finds a one-to-one assignment with distances capped at 30 m. It rejects matches at or above that limit. An estimate can count even during an occlusion.
- **IDF1** uses one assignment of track IDs to drone IDs over the whole run. It rewards following the same drone consistently. A value of 1 is perfect.
- **Position RMSE** is the root mean square of matched 3D distances. The separate `error` column in the CSV is a per-drone score that also charges 15 m for each miss and false track.
- **Two-second mean error** is the mean 3D distance between a forecast and the original drone eight scans later. [The evaluator](../autotrack/session.py) fixes the match at forecast time. Subsequent loss of contact or a changed ID cannot erase a poor prediction. Each city has equal weight in the reported mean. Forecast counts are totals.
- **Honest forecasts** (`forecast_honest`) is the share of drones that end up inside the region the forecast gives a 90% probability. The ideal is 90%. A higher share means the regions are too wide, a lower one that they are too narrow.
- **Same ID after cover** counts a success when a previously matched drone is hidden from every dish for at least one second and has the original ID three seconds after it emerges. If the drone disappears again before that check, the gap continues. Episodes still pending at the end do not count.
- **Other CSV fields** report unmatched tracks per true drone observation (`false_rate`), ID changes per drone-minute (`switches`) and the share of matches inside the estimated 95% region (`honest`). The console also reports median step time, which varies by machine.

## Reproduce the results

The reference runs use Python 3.12.3 on Linux x86-64, NumPy 2.5.5 and SciPy 1.18.1 from the [lockfile](../uv.lock). Seeds 201–224 are outside the [training flights](../scripts/forecast_data.py), which start at seed 1000, and the flights that selected the networks, seeds 500–669. All measurements are from simulation. The benchmark never supplies future observations, true positions or flight plans to the forecaster.

From the repository root, run the following commands. The CSVs are written to the current directory so the reference files stay intact.

```sh
export OPENBLAS_NUM_THREADS=1
uv run --locked --python 3.12 python -m autotrack.benchmark city maze fast storm --seeds 201-224 --jobs 8 --csv director.csv
uv run --locked --python 3.12 python -m autotrack.benchmark city --seeds 201-224 --jobs 8 --sweep --csv sweep.csv
uv run --locked --python 3.12 python -m autotrack.benchmark city maze fast storm --seeds 201-224 --jobs 8 --placed --csv placed.csv
uv run --locked --python 3.12 python -m autotrack.benchmark crossing swarm evasive crowd clutter weak glint misaligned outage --seeds 201-212 --jobs 8 --placed --csv placed-others.csv
uv run --locked --python 3.12 python -m autotrack.benchmark guard --seeds 325-374 --jobs 8 --csv guard.csv
uv run --locked --python 3.12 python -m autotrack.benchmark prison --seeds 2000-2049 --jobs 8 --csv prison.csv
```

The bundled `guard.csv` and `prison.csv` also hold the runs with `--guard-policy behaviour` and `--guard-policy replies`.

The bundled `placed.csv` holds both runs with planned positions. For the corner dishes in the nine other scenarios, leave out `--placed`.

For a quick check, use `--seeds 201 --jobs 1`. Reducing the worker count only changes how many cities run in parallel. Different platforms and numerical libraries can change borderline associations. The raw files make those differences visible at the level of a single city.
