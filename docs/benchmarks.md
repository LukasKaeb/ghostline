# Tracking benchmarks

[Ghostline](../README.md) · [Raw scores](results/director.csv) · [Sweep baseline](results/sweep.csv) · [Metric definitions](../autotrack/metrics.py)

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
```

For a quick check, use `--seeds 201 --jobs 1`. Reducing the worker count only changes how many cities run in parallel. Different platforms and numerical libraries can change borderline associations. The raw files make those differences visible at the level of a single city.
