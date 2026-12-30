"""Guard mode: the dishes protect one building and have to find out which drones are a threat to it."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Verdict = Literal["unknown", "friend", "threat"]
Reply = Literal["valid", "wrong", "silent"]  # what came back when a dish asked a drone to identify itself


@dataclass(frozen=True)
class Identity:
    """What the system believes about one track. It never sees the truth."""

    verdict: Verdict
    hostile: float  # probability that it is an intruder
    danger: float  # probability that it reaches the building soon, from the forecast paths
    arrival: float  # seconds until it could be there, inf if it is not on its way
    asked: int = 0  # how often a dish asked it
    reply: Reply | None = None  # the last answer


@dataclass(frozen=True)
class Removal:
    """A track was called a threat, so the drone there was taken out of the simulation."""

    time: float
    track: int
    position: np.ndarray
    drone: int | None  # the simulated drone that was there, None if there was none
    friend: bool  # a mistake
    warning: float  # seconds it would still have needed to the building


@dataclass(frozen=True)
class GuardView:
    """The state of guard mode after one step, for the viewer and the scores."""

    building: np.ndarray  # (2, 3): opposite corners of the protected building
    reach: float  # metres from the building at which an intruder has got through
    identities: dict[int, Identity]  # by track id
    asking: dict[int, int]  # by dish number: the track it asks in this step instead of scanning
    intruders: frozenset[int]  # simulated drones, only for scoring and for showing the truth
    removals: tuple[Removal, ...] = ()  # all so far
    breaches: tuple[tuple[float, int], ...] = ()  # time and simulated drone of each intruder that got through
    scores: dict[str, float] = field(default_factory=dict)
