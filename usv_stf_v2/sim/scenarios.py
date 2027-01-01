"""Frozen scenario families. Everything except Scenario.mission is evaluator private.

Coordinates are ENU metres. Traffic drivers are exogenous, continuous and
sampled analytically on the actual integration clock. All random choices use
independent, named streams derived from a case seed and fleet dimensions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray

from .fossen_plant import Environment, FossenPlant, Hydro, RADIUS, trim_state
from .types import DECISION_NS, ChannelMap, Mission, Polyline, Vec2
from .wire import validate_mission

Array = NDArray[np.float64]
SCENARIOS = tuple(f"S{k}" for k in range(1, 13))
LAYOUTS = ("v", "trapezoid", "staggered")
NS = 1_000_000_000


def tuples(x: Array) -> Polyline:
    return tuple((float(a), float(b)) for a, b in x)


def layout_offsets(n: int, layout: str | None = None) -> Array:
    """Centred slots [N,2], conventional front-first ordering where possible."""
    if type(n) is not int or n < 1:
        raise ValueError("positive fleet size required")
    layout = (layout or ("triangle" if n == 3 else "v")).lower()
    if layout == "triangle" and n == 3:
        a = np.arange(3) * (2 * math.pi / 3)
        points = 1.25 * np.column_stack((np.cos(a), np.sin(a)))
    elif layout == "v":
        j = np.arange(n) - (n - 1) / 2
        points = np.column_stack((-1.3 * abs(j), .94 * j))
        points = points[np.lexsort((-j, abs(j)))]
        if n == 2:
            points[:, 1] *= 1.5
    elif layout == "trapezoid" and n >= 3:
        a = n // 2
        rows = [np.column_stack((np.full(k, x), 1.76 * (np.arange(k) - (k - 1) / 2)))
                for k, x in ((a, .92), (n - a, -.92))]
        points = np.vstack(rows)
    elif layout == "staggered":
        j = np.arange(n)
        points = np.column_stack((-1.32 * j, .52 * (-1.) ** j))
    else:
        raise ValueError(f"invalid layout {layout} at N={n}")
    return points - points.mean(axis=0)


@dataclass(frozen=True, slots=True)
class Driver:
    """Private contact kinematics. A 4+4+4 s trapezoid changes speed unannounced."""
    start: Vec2
    velocity: Vec2
    radius: float = RADIUS
    brake_s: float | None = None
    slow_speed_mps: float = .05

    def sample(self, time: Array) -> tuple[Array, Array]:
        """Position and instantaneous signed velocity, each [T,2]."""
        p = np.asarray(self.start) + time[:, None] * np.asarray(self.velocity)
        v = np.broadcast_to(self.velocity, p.shape).astype(float, copy=True)
        if self.brake_s is not None:
            h = np.clip(time - self.brake_s, 0., 12.)
            a, b = np.maximum(h - 4., 0.), np.maximum(h - 8., 0.)
            delta = -self.slow_speed_mps - self.velocity[0]
            p[:, 0] += delta * (h*h - a*a - b*b) / 8.
            v[:, 0] += delta * (h - a - b) / 4.
        return p, v


@dataclass(frozen=True, slots=True)
class SensorProfile:
    """Independent bounded uniform errors and communication delay at 50 Hz."""
    position_bound_m: float = .005
    velocity_bound_mps: float = .004
    yaw_bound_rad: float = .002
    rate_bound_radps: float = .002
    delay_ticks: int = 0
    period_ticks: int = 5
    coverage_loss_s: float | None = None


@dataclass(frozen=True, slots=True)
class Qualification:
    """Private offline layout check. Never a policy input or a performance row."""
    reaction_s: float
    bypass_gap_m: float
    bypass_end_s: float
    rejected_layouts: int
    attempts: int


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    seed: int
    variant: str
    layout: str
    mission: Mission
    initial_xy: Polyline
    trim_speed: float
    drivers: tuple[Driver, ...]
    sensor: SensorProfile
    hydro: tuple[Hydro, ...]
    environment: Environment
    passage_planes: Vec2
    minimum_exposure_s: float
    qualification: Qualification | None = None
    timed_strip: bool = False

    @property
    def n(self) -> int:
        return len(self.mission.member_ids)

    @property
    def duration_s(self) -> float:
        return self.mission.deadline_ns / NS

    @property
    def initial_state(self) -> Array:
        return trim_state(np.asarray(self.initial_xy), self.trim_speed)

    def traffic(self, time: Array) -> tuple[Array, Array]:
        """Private positions and velocities [T,M,2], M may be zero."""
        if not self.drivers:
            return np.empty((len(time), 0, 2)), np.empty((len(time), 0, 2))
        samples = [d.sample(time) for d in self.drivers]
        return tuple(np.stack(component, axis=1) for component in zip(*samples))

    def plant(self, rate_hz: int = 200, duration_s: float | None = None) -> FossenPlant:
        """Build an independent reset, including the private physical traffic tape."""
        duration = self.duration_s if duration_s is None else duration_s
        time = np.arange(round(rate_hz * duration) + 1) / rate_hz
        traffic, _ = self.traffic(time)
        return FossenPlant(self.initial_state, rate_hz=rate_hz, duration_s=duration,
                           hydro=self.hydro, env=self.environment, chart=self.mission.channel,
                           traffic_xy=traffic, traffic_radii=np.array([d.radius for d in self.drivers]),
                           trim_speed=self.trim_speed)


def _chart(length: float, half: float, throat: tuple[float, float, float, float] | None,
           holes: tuple[Polyline, ...]) -> ChannelMap:
    """Straight centreline with optional piecewise-linear, finite taper."""
    top = [(0., half), (length, half)]
    if throat:
        a, b, width, ramp = throat
        top[1:1] = [(a - ramp, half), (a, width / 2), (b, width / 2), (b + ramp, half)]
    inner = [(x, y - .45) for x, y in top]
    inner[0], inner[-1] = (.45, half - .45), (length - .45, half - .45)

    def polygon(row: list[Vec2]) -> Polyline:
        return tuple(row + [(x, -y) for x, y in reversed(row)])
    return ChannelMap((30., 120.), (0., 0.), 0., ((0., 0.), (length, 0.)),
                      polygon(top), polygon(inner), holes)


def _box(x: float, y: float, a: float, b: float) -> Polyline:
    return ((x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b))


def _draw(name: str, seed: int, n: int, layout: str, index: int, retry: int) -> Scenario:
    """One case draw. Index balances public strata without encoding a driver in IDs."""
    k = int(name[1:])
    streams = np.random.SeedSequence([seed, k, n, retry, 829]).spawn(4)
    chart_rng, driver_rng, plant_rng, initial_rng = [np.random.default_rng(s) for s in streams]
    u = driver_rng.uniform
    start, finish, length, half = 4., 36., 41., 5.
    throat, holes = None, ()
    drivers: list[Driver] = []
    speed, limit = .70, 1.15
    sensor = SensorProfile()
    hydro = (Hydro(),) * n
    env = Environment()
    exposure = 0.
    planes = (15., 24.)
    variant = "ordinary"
    strip = False
    peer = 1.05
    offsets = layout_offsets(n, layout)
    margin_x = float(np.max(abs(offsets[:, 0]))) + 1.1
    margin_y = float(np.max(abs(offsets[:, 1]))) + 1.
    if k == 1:
        variant = "open_cruise"
        half = float(chart_rng.uniform(4.8, 6.))
    elif k == 2:
        width, reach = ((6.5, 14.), (7., 9.))[index % 2]
        variant = f"reversal_{width:g}x{reach:g}"
        center = 23.
        half, length, finish = 5., 51., 46.
        planes = (center - reach/2, center + reach/2)
        throat = (*planes, width, 2.)
        drivers.append(Driver((center, 0.), (0., 0.)))
    elif k == 3:
        speed, half, length, finish = .575, 4.7, 76., 72.
        variant = "orientation_40" if index % 2 == 0 else "tapered"
        planes = (37.45, 38.55)
        width = 7.5 if index % 2 == 0 else float(chart_rng.uniform(6.3, 8.1))
        throat = (*planes, width, 1.9)
        drivers.append(Driver((72 + 1.25 * math.sqrt(3), 0.), (-speed, 0.)))
    elif k == 4:
        variant = "head_on"
        drivers.append(Driver((float(u(34., 38.)), float(u(-.38, .38))), (-float(u(.52, .79)), 0.)))
    elif k == 5:
        variant = "crossing"
        side = float(driver_rng.choice([-1., 1.]))
        x = float(u(19., 23.))
        y = side * float(u(4., 4.5))
        meeting = (x - start) / speed + float(u(-1.6, 1.6))
        drivers.append(Driver((x, y), (0., -y / meeting)))
    elif k in (6, 7):
        start, finish, length, speed, half = 4., 86., 92., .575, 4.
        planes = (26., 51.)
        s, contact_v = float(u(67.4, 68.6)), float(u(.60, .80))
        d = float(u(4., 8.)) if index % 3 == 0 else float(u(8., 20.))
        y = float(driver_rng.choice([-1, 1])) * float(u(1.051, 1.2))
        if k == 6:
            variant = "close_switch" if d < 8 else "high_offset_switch"
        else:
            variant = ("first_brake", "second_brake", "both_brake")[index % 3]
            exposure = 240.
        for j in (0, 1):
            change = k == 7 and (index % 3 in (j, 2))
            brake = float(u(24., 42.)) if change else None
            drivers.append(Driver((s + j*d, (-1.)**j * y), (-contact_v, 0.), brake_s=brake))
    elif k == 8:
        half, length, finish = 5.4, 55., 50.
        variant = "two_islands"
        x = float(chart_rng.uniform(18.5, 20.5))
        holes = (_box(x, 1.65, 1.25, .66), _box(35., -1.68, 1.6, .72))
        planes = (x-1.25, 36.6)
        drivers = [Driver((49., float(u(-.44, .25))), (-float(u(.51, .73)), 0.)),
                   Driver((41., float(u(-3.6, -3.1))), (-.22, .021))]
    elif k in (9, 10, 11):
        if k == 9:
            env = Environment(float(plant_rng.uniform(-.14, .14)),
                              float(plant_rng.uniform(-2.4, 2.4)),
                              float(plant_rng.uniform(.035, .13)),
                              float(plant_rng.uniform(-math.pi, math.pi)), True)
            variant = "current_wind_wave"
        elif k == 10:
            # Endpoints deliberately present, 100–200 ms in 20 ms increments.
            j = index % 6
            sensor = SensorProfile((5, 13, 21, 29, 37, 45)[j] * .001,
                                   .006 + .004*j, .004 + .001*j, .003, 5+j)
            variant = f"delayed_{20*(5+j)}ms"
        else:
            draws = plant_rng.uniform([.83, .78, .72], [1.18, 1.23, 1.32], size=(n, 3))
            hydro = tuple(Hydro(*map(float, a)) for a in draws)
            variant = "heterogeneous"
        if index % 2:
            drivers.append(Driver((37., float(u(-.25, .25))), (-float(u(.52, .68)), 0.)))
    elif k == 12:
        finish, length, half = 46., 51., 5.2
        planes = (22., 26.)
        variant = ("compact_reach", "timed_strip", "open_scaling")[index % 3]
        if variant == "timed_strip":
            # Sides encode .60 m of available centre width after disk erosion.
            throat = (*planes, .60 + 2 * RADIUS, 4.)
            speed, peer, limit, strip = .75, 1., 1., True
        elif variant == "compact_reach":
            throat = (*planes, 3.15, 4.)
        else:
            drivers.append(Driver((41., float(u(-.18, .18))), (-.57, 0.)))
    if n not in (3, 5):
        # The controlled experiment uses N=3 and 5. Extra hulls need staging room.
        start, half = max(start, margin_x), max(half, margin_y)
        length = max(length, finish + margin_x)
    chart = _chart(length, half, throat, holes)
    duration = (finish - start) / speed
    deadline = 240. if k == 7 else math.ceil(duration * 1.36 + 14.)
    mission = Mission(chart, tuple(f"u{i+1:02}" for i in range(n)), tuples(offsets),
                      (start, finish), round(duration * NS), round(deadline * NS),
                      limit, peer, .48, DECISION_NS)
    validate_mission(mission)
    xy = offsets + np.array([start, 0.]) + initial_rng.uniform(-.014, .014, (n, 2))
    return Scenario(name, seed, variant, layout, mission, tuples(xy), speed, tuple(drivers),
                    sensor, hydro, env, planes, exposure, timed_strip=strip)


def strip_benchmark(n: int = 5, opening_s: float = 7.4) -> dict[str, float | bool]:
    """Analytic, preformed centre-strip diagnostic, separate from the dynamic run.

    The affine bound requires a V with k steps per arm. The unsupported 7.1 s
    case is deliberately infeasible even with unrestricted labels at N=5.
    """
    if n < 3 or n % 2 == 0 or n > 5 or opening_s <= 0:
        raise ValueError("N=3 or N=5 is required for this 4 m strip argument")
    k = (n - 1) // 2
    affine = 4 + 2*k*math.sqrt(1 - (.6/k)**2)
    unrestricted = 4 + 2*k*.8
    return {"opening_s": opening_s, "affine_s": affine, "free_s": unrestricted,
            "affine_possible": affine <= opening_s, "free_possible": unrestricted <= opening_s}


@lru_cache(maxsize=256)
def make_scenario(name: str | int, seed: int, n: int = 3, *, layout: str | None = None,
                  variant_index: int | None = None) -> Scenario:
    """Deterministic frozen or user-supplied seed. Only accepted layouts are returned."""
    from .qualification import certify
    name = f"S{name}" if type(name) is int else name.upper()
    if name not in SCENARIOS or type(seed) is not int or seed < 0:
        raise ValueError("unrecognized scenario or seed")
    index = seed if variant_index is None else variant_index
    if type(index) is not int or index < 0:
        raise ValueError("nonnegative stratum index required")
    if layout is None:
        layout = "triangle" if n == 3 else (LAYOUTS[(index // 3 + index + (2 if name == "S12" else 0)) % 3] if n == 5 else "v")
    for retry in range(8):
        scenario = _draw(name, seed, n, layout.lower(), index, retry)
        proof = certify(scenario, retry)
        if proof is not None:
            return replace(scenario, qualification=proof)
    raise ValueError("no reaction-time and full-RK4 bypass witness in eight draws")

