"""The object a simulation talks to."""

from collections.abc import Callable, Sequence

from .director import Director
from .sensors import Sensor
from .tracker import Track, Tracker


class TrackingSystem:
    def __init__(self, tracker: Tracker, sensors: Sequence[Sensor], director: Director):
        self.tracker = tracker
        self.sensors = list(sensors)
        self.director = director

    def step(self, time: float, scan: Callable[[Sensor], object], skip: Sensor | None = None) -> list[Track]:
        """Aim the sensors, collect a scan from each, and return the confirmed tracks at `time`.

        `scan(sensor)` is supplied by the simulation. It returns the detections as rows, in the
        format that `sensor.measure` produces. A busy sensor (`skip`) contributes no scan at all.
        """
        sensors = [s for s in self.sensors if s is not skip]
        if not sensors:
            self.tracker.predict(time)
        if self.tracker.time is not None and time > self.tracker.time:
            self.director.aim(self.tracker, sensors, time - self.tracker.time)
        for sensor in sensors:
            self.tracker.update(time, sensor, scan(sensor))
        return self.tracker.confirmed
