"""Quadrotor flight: rigid-body physics, a flight controller and wind, for many drones at once.

Each drone has four rotors that can only push along the body axis. To accelerate sideways it has to
tilt, tilting takes torque, and torque comes from speeding rotors up and down, which takes time.
The numbers describe a 6.5 kg industrial drone. A racing drone weighs less, but what counts is thrust and
drag relative to the weight, so it is the same drone with stronger rotors.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .obstacles import Obstacles
from .sim import Flaws, Simulation, Target

GRAVITY = 9.81
MASS = 6.5
WEIGHT = np.array([0., 0., -MASS * GRAVITY])
INERTIA = np.array([0.25, 0.25, 0.45])
ARM = 0.45
MAX_ROTOR_THRUST = 0.5 * MASS * GRAVITY  # all four together lift twice the weight
RACING_THRUST = 2.0  # times as strong
ROTOR_LAG = 0.06  # seconds
ROTOR_TORQUE = 0.03  # yaw torque per newton of thrust
DRAG = 0.07  # newtons per (m/s)^2
MAX_TILT = np.radians(35)
MAX_CLIMB, MAX_SINK = 5.0, 3.0
RACING_CLIMB, RACING_SINK = 15.0, 10.0
BRAKING = 2.5  # m/s^2, before a waypoint
ATTITUDE_RATE = np.array([8.0, 8.0, 3.0])  # how fast the controller corrects roll, pitch and yaw, rad/s
CLEARANCE = 25.0  # planned distance to buildings
PHYSICS_DT = 0.01
SAMPLE_EVERY = 5  # physics steps between the poses kept for display

_angles = np.radians([45, 135, 225, 315])
_x, _y, _spin = ARM * np.cos(_angles), ARM * np.sin(_angles), np.array([1, -1, 1, -1])
MIXER = np.array([np.ones(4), _y, -_x, ROTOR_TORQUE * _spin])  # rotor thrusts -> total thrust, torques
UNMIXER = np.linalg.inv(MIXER)


class FlightForces(NamedTuple):
    """Display samples in world coordinates, one row per pose. Rotor loads are in body order."""

    thrust: np.ndarray  # N
    drag: np.ndarray  # N
    rotors: np.ndarray  # N per motor, starting at front left
    wind: np.ndarray  # m/s, including the local gust


@dataclass(frozen=True)
class Leg:
    """One part of a mission: fly to a place, and stay there for a while."""

    place: np.ndarray
    hold: float = 0.0  # seconds
    radius: float = 15.0  # metres at which it has arrived


@dataclass
class Drone(Target):
    cruise: float = 12.0
    agility: float = 5.0  # hardest acceleration that the controller asks for, m/s^2
    attitude: np.ndarray = field(default_factory=lambda: np.array([0.0, 0, 0, 1]))  # quaternion x, y, z, w
    rates: np.ndarray = field(default_factory=lambda: np.zeros(3))  # body frame, rad/s
    rotors: np.ndarray = field(default_factory=lambda: np.full(4, MASS * GRAVITY / 4))  # newtons
    heading: float = 0.0
    gust: np.ndarray = field(default_factory=lambda: np.zeros(3))
    waypoint: np.ndarray | None = None
    patience: float = np.inf  # seconds until it picks a new waypoint even if it has not arrived; short means dodging
    chosen: float = 0.0  # when it picked the waypoint
    racing: bool = False  # strong rotors, and it swings round to the next waypoint without stopping
    leader: "Drone | None" = None  # keeps formation with this drone instead of flying its own way
    offset: Callable[[float], np.ndarray] | None = None  # its place relative to the leader, by time
    route: list[np.ndarray] = field(default_factory=list)  # fixed waypoints, in flight order
    legs: list[Leg] = field(default_factory=list)  # the rest of its mission. The last leg never ends
    arrived: float = np.inf  # when it got to the place of the current leg


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)


def spin(q: np.ndarray, rates: np.ndarray, dt: float) -> np.ndarray:
    """Turn the attitude by body rates for dt seconds."""
    x, y, z, w = q.T
    a, b, c = rates.T
    q = q + 0.5 * dt * np.stack(
        [w * a + y * c - z * b, w * b + z * a - x * c, w * c + x * b - y * a, -x * a - y * b - z * c], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def steer(p, v, waypoint, cruise, agility, racing):
    """The velocity that leads to the waypoint, and the force that the rotors should give for it."""
    way = waypoint - p
    distance = np.linalg.norm(way, axis=1, keepdims=True)
    # Brake early enough to stop at the waypoint, and keep the direction when climbing is the limit.
    braking = np.where(racing, agility / 2, BRAKING)[:, None]
    speed = np.minimum(cruise[:, None], np.sqrt(2 * braking * distance))
    wanted = way / np.maximum(distance, 1e-6) * speed
    limit = np.where(wanted[:, 2] > 0, np.where(racing, RACING_CLIMB, MAX_CLIMB), np.where(racing, RACING_SINK, MAX_SINK))
    wanted *= np.minimum(1, limit / np.maximum(np.abs(wanted[:, 2]), 1e-6))[:, None]

    push = 1.2 * (wanted - v)
    push *= np.minimum(1, agility / np.maximum(np.linalg.norm(push, axis=1), 1e-6))[:, None]
    force = MASS * push + DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v
    force[:, 2] = np.maximum(force[:, 2] + MASS * GRAVITY, 0.3 * MASS * GRAVITY)
    sideways = np.linalg.norm(force[:, :2], axis=1)
    tilt = np.maximum(np.tan(MAX_TILT), 1.2 * agility / GRAVITY)
    force[:, :2] *= np.minimum(1, tilt * force[:, 2] / np.maximum(sideways, 1e-6))[:, None]
    return wanted, force


def control(p, v, R, rates, heading, waypoint, cruise, agility, racing):
    """Rotor thrusts that fly towards the waypoint, and the direction the drone wants to face."""
    wanted, force = steer(p, v, waypoint, cruise, agility, racing)
    up = force / np.linalg.norm(force, axis=1, keepdims=True)
    ahead = np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], axis=1)
    left = np.cross(up, ahead)
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    goal = np.stack([np.cross(left, up), left, up], axis=2)
    error = np.swapaxes(goal, 1, 2) @ R
    error = 0.5 * (error - np.swapaxes(error, 1, 2))
    error = np.stack([error[:, 2, 1], error[:, 0, 2], error[:, 1, 0]], axis=1)
    torque = INERTIA * (-(ATTITUDE_RATE**2) * error - 1.8 * ATTITUDE_RATE * rates) + np.cross(rates, INERTIA * rates)
    thrust = np.sum(force * R[:, :, 2], axis=1)
    limit = MAX_ROTOR_THRUST * np.where(racing, RACING_THRUST, 1)[:, None]
    return np.clip(np.c_[thrust, torque] @ UNMIXER.T, 0, limit), wanted


class FlightSimulation(Simulation):
    """Drones that fly from waypoint to waypoint around the obstacles, pushed about by wind."""

    def __init__(self, drones, obstacles: Obstacles, flight_box, seed: int = 0, wind=(4.0, 1.5, 0.0), gusts: float = 1.5, flaws: Flaws = Flaws()):
        super().__init__(drones, seed, flaws)
        self.obstacles = obstacles
        self.keep_out = obstacles.inflated(CLEARANCE)
        self.near = obstacles.inflated(CLEARANCE / 2)
        self.flight_box = np.asarray(flight_box, float)
        self.wind = np.asarray(wind, float)
        self.gusts = gusts
        self.poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # positions and attitudes during the last step
        self.forces: dict[int, FlightForces] = {}

    def _next_waypoint(self, position: np.ndarray) -> np.ndarray:
        """A random place that can be reached in a straight line."""
        lo, hi = self.flight_box
        places = self.rng.uniform(lo, hi, (80, 3))
        places = places[np.linalg.norm(places - position, axis=1) > 120]
        reachable = places[self.keep_out.clear(position, places)]
        if len(reachable):
            return reachable[0]
        # Hemmed in: climb above the roofs, where every direction is open.
        return np.r_[position[:2], self.keep_out.hi[:, 2].max() + 5]

    def _swing_round(self, drone: Drone, position: np.ndarray, velocity: np.ndarray) -> np.ndarray | None:
        """A random place that can be reached without stopping, although the turn there is wide."""
        places = self.rng.uniform(*self.flight_box, (40, 3))
        places = places[np.linalg.norm(places - position, axis=1) > 120]
        p, v = np.tile(position, (len(places), 1)), np.tile(velocity, (len(places), 1))
        cruise, agility, racing = (np.full(len(p), a) for a in (drone.cruise, drone.agility, True))
        push = np.tile(drone.rotors.sum() * rotation_matrix(drone.attitude[None])[0][:, 2], (len(p), 1))
        free = np.ones(len(p), bool)
        for _ in range(50):  # 5 seconds, by then it has turned
            push = push + 0.3 * (steer(p, v, places, cruise, agility, racing)[1] - push)  # it has to tilt first
            air = v - self.wind
            force = push - DRAG * np.linalg.norm(air, axis=1, keepdims=True) * air
            v = v + 0.1 * (force / MASS - [0, 0, GRAVITY])
            p = p + 0.1 * v
            free &= ~self.near.contains(p) & (p[:, 2] > CLEARANCE)
        for i in np.flatnonzero(free):
            if self.near.clear(p[i], places[i][None])[0]:
                return places[i]
        return None

    def _formation_waypoint(self, drone: Drone, position, leader_position, leader_velocity, time: float) -> np.ndarray:
        """Aims ahead of the leader, because the controller lags behind a moving goal."""
        ahead = leader_position + 3 * leader_velocity
        place = ahead + drone.offset(time)
        blocked = not self.near.clear(leader_position, place[None])[0] or not self.near.clear(position, place[None])[0]
        return ahead if blocked else place

    def advance(self, dt: float) -> None:
        self.time += dt
        drones = self.active
        steps = round(dt / PHYSICS_DT)
        self.poses = {}
        self.forces = {}
        if not drones:
            return
        p, v, q, rates, rotors, gust = (
            np.array([getattr(d, name) for d in drones])
            for name in ("position", "velocity", "attitude", "rates", "rotors", "gust"))
        heading, cruise, agility, racing = (
            np.array([getattr(d, name) for d in drones]) for name in ("heading", "cruise", "agility", "racing"))
        samples = []
        for step in range(steps):
            now = self.time - dt + step * PHYSICS_DT
            for i, d in enumerate(drones):
                if d.legs:
                    leg = d.legs[0]
                    if len(d.legs) > 1 and np.sum((leg.place - p[i]) ** 2) < leg.radius**2:
                        d.arrived = min(d.arrived, now)
                    if now - d.arrived >= leg.hold:
                        d.legs.pop(0)
                        d.arrived = np.inf
                    d.waypoint = d.legs[0].place
                elif d.route:
                    if len(d.route) > 1 and np.sum((d.route[0] - p[i]) ** 2) < 15**2:
                        d.route.pop(0)
                    d.waypoint = d.route[0]
                elif d.leader is not None:
                    if step % 5 == 0:
                        j = drones.index(d.leader)
                        d.waypoint = self._formation_waypoint(d, p[i], p[j], v[j], now)
                elif d.racing and d.waypoint is not None:
                    # If it finds no way on, it brakes for the waypoint and keeps looking.
                    left = np.linalg.norm(d.waypoint - p[i]) - v[i] @ v[i] / d.agility
                    if step == 0 and (left < 15 or now - d.chosen > d.patience):
                        place = self._swing_round(d, p[i], v[i])
                        if place is not None:
                            d.waypoint, d.chosen = place, now + d.patience * self.rng.uniform(-0.4, 0.4)
                elif d.waypoint is None or np.sum((d.waypoint - p[i]) ** 2) < 15**2 or now - d.chosen > d.patience:
                    d.waypoint, d.chosen = self._next_waypoint(p[i]), now
                    if np.isfinite(d.patience):
                        d.chosen += d.patience * self.rng.uniform(-0.4, 0.4)
            waypoint = np.array([d.waypoint for d in drones])
            R = rotation_matrix(q)
            command, wanted = control(p, v, R, rates, heading, waypoint, cruise, agility, racing)
            turn = np.arctan2(wanted[:, 1], wanted[:, 0]) - heading
            turn = (turn + np.pi) % (2 * np.pi) - np.pi
            moving = np.hypot(wanted[:, 0], wanted[:, 1]) > 1
            heading = heading + moving * np.clip(turn, -1.5 * PHYSICS_DT, 1.5 * PHYSICS_DT)

            # Gusts drift randomly but always fall back to the mean wind within a few seconds.
            noise = self.rng.normal(0, self.gusts * np.sqrt(2 * PHYSICS_DT / 3.0), gust.shape)
            gust = gust * (1 - PHYSICS_DT / 3.0) + noise
            rotors = rotors + (command - rotors) * PHYSICS_DT / ROTOR_LAG
            thrust_torque = rotors @ MIXER.T
            air = v - self.wind - gust
            thrust = thrust_torque[:, :1] * R[:, :, 2]
            drag = -DRAG * np.linalg.norm(air, axis=1, keepdims=True) * air
            v = v + ((thrust + drag) / MASS - [0, 0, GRAVITY]) * PHYSICS_DT
            p = p + v * PHYSICS_DT
            rates = rates + (thrust_torque[:, 1:] - np.cross(rates, INERTIA * rates)) / INERTIA * PHYSICS_DT
            q = spin(q, rates, PHYSICS_DT)
            if (step + 1) % SAMPLE_EVERY == 0:
                samples.append((p, q, thrust, drag, rotors, self.wind + gust))

        # Stack once per channel so pose and force samples share the same time index.
        if samples:
            positions, attitudes, *loads = (np.stack(channel, axis=1) for channel in zip(*samples))
        for i, d in enumerate(drones):
            d.position, d.velocity, d.attitude = p[i], v[i], q[i]
            d.rates, d.rotors, d.gust, d.heading = rates[i], rotors[i], gust[i], float(heading[i])
            if samples:
                self.poses[d.id] = positions[i], attitudes[i]
                self.forces[d.id] = FlightForces(*(values[i] for values in loads))
