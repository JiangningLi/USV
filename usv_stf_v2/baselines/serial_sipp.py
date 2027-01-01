"""B6. Reversible serial reconfiguration and safe-interval primitive search.

This finite graph is a marine adaptation inspired by serial channel guidance
and SIPP-IP. It is a parallel set of lane/speed chains with a brake-and-wait
branch at the root. There is no mid-edge waiting or graph completeness claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .common import (Array, DT, Fix, Planner, approach_times, bound, follow, norm,
                     order_column, staged)
from .prediction import chord_squared

Interval = tuple[float, float]


def safe_intervals(blocked: list[Interval], horizon: float) -> list[Interval]:
    """Complement of closed collision windows on [0,horizon], excluding touches."""
    safe: list[Interval] = []
    lower = 0.
    for a, b in sorted(blocked):
        if b < lower or a > horizon or a > b:
            continue
        if a > lower:
            safe.append((lower, math.nextafter(a, -math.inf)))
        lower = max(lower, math.nextafter(b, math.inf))
        if lower > horizon:
            break
    if lower <= horizon:
        safe.append((lower, horizon))
    return safe


def _linear_interval(offset: Array, slope: Array, low: Array | float,
                     high: Array | float) -> tuple[Array, Array]:
    """Solve low <= offset+slope*d <= high elementwise, including zero slope."""
    moving = abs(slope) > 1e-14
    s = np.where(moving, slope, 1.)
    a, b = (low-offset)/s, (high-offset)/s
    valid = (offset >= low) & (offset <= high)
    return (np.where(moving, np.minimum(a, b), np.where(valid, -np.inf, np.inf)),
            np.where(moving, np.maximum(a, b), np.where(valid, np.inf, -np.inf)))


def forbidden_departure(start: Array, end: Array, v: Array, radius: Array) -> tuple[Array, Array]:
    """Exact collision windows for a translated edge versus a CV disk.

    Inputs are relative endpoints [...,2] at departure zero, velocity [...,2]
    of the obstacle, and required centre distance [...]. Delaying both edge
    times by d subtracts d*v. Intersect that ray with the chord's capsule.
    The capsule is convex, so each preimage is one interval or empty.
    """
    ux, uy = end[..., 0]-start[..., 0], end[..., 1]-start[..., 1]
    x, y = start[..., 0], start[..., 1]
    vx, vy = v[..., 0], v[..., 1]
    uu = ux*ux+uy*uy
    vv = vx*vx+vy*vy
    stationary = vv <= 1e-16
    speed2 = np.maximum(vv, 1e-16)
    lo, hi = np.inf, -np.inf
    for point in (start, end):
        px, py = point[..., 0], point[..., 1]
        mid = (px*vx+py*vy)/speed2
        disc = radius**2 - (px*vy-py*vx)**2/speed2
        half = np.sqrt(np.maximum(0., disc)/speed2)
        lo = np.minimum(lo, np.where(disc >= 0., mid-half, np.inf))
        hi = np.maximum(hi, np.where(disc >= 0., mid+half, -np.inf))
    # Interior projection on the segment and perpendicular strip constraints.
    width = radius*np.sqrt(uu)
    a, b = _linear_interval(ux*y-uy*x, uy*vx-ux*vy, -width, width)
    c, d = _linear_interval(-ux*x-uy*y, ux*vx+uy*vy, 0., uu)
    left, right = np.maximum(a, c), np.minimum(b, d)
    hit = (uu > 1e-16) & (left <= right)
    lo = np.where(hit, np.minimum(lo, left), lo)
    hi = np.where(hit, np.maximum(hi, right), hi)
    fixed_hit = chord_squared(start, end) <= radius**2
    return (np.where(stationary, np.where(fixed_hit, -np.inf, np.inf), lo),
            np.where(stationary, np.where(fixed_hit, np.inf, -np.inf), hi))


def propagate(paths: Array, times: Array, obstacles: Array, radius: Array,
              horizon: float) -> list[list[Interval]]:
    """Project safe departure intervals through each deterministic motion chain.

    paths [K,H,N,2], relative times [H], obstacle rows [M,5] and combined
    radii [N,M]. Subtracting the node time maps all vertex and swept-edge
    conflicts to root departure time. No instantaneous stops along a chain.
    """
    k = len(paths)
    if not len(obstacles):
        return [[(0., horizon)] for _ in range(k)]
    velocity = obstacles[:, 2:4]
    predicted = obstacles[:, :2] + times[:, None, None]*velocity
    delta = paths[..., None, :]-predicted[:, None, :, :]
    lo, hi = forbidden_departure(delta[:, :-1], delta[:, 1:], velocity, radius)
    conflict = (lo <= hi) & (hi >= 0.) & (lo <= horizon)
    windows = []
    for j in range(k):
        times_in = lo[j][conflict[j]].tolist()
        times_out = hi[j][conflict[j]].tolist()
        windows.append(safe_intervals(list(zip(times_in, times_out)), horizon))
    return windows


@dataclass(frozen=True, slots=True)
class Schedule:
    """One feasible root interval, a fixed queue order, and a speed primitive."""
    lane: float
    speed: float
    departure: float
    reverse: bool
    cost: float
    interval: Interval
    feasible: bool


class B6_SerialSIPP(Planner):
    """Online lane reservation for a train of labelled underactuated vessels."""
    name = "B6_SerialSIPP"

    def _reset(self) -> None:
        gap = self._spacing(self.cfg["spacing"])
        self.columns = np.stack([order_column(self.slots, gap, reverse_ties=reverse)
                                 for reverse in (False, True)])
        self.reverse = False
        self.phase = self.bias = self.lateral = 0.
        self.schedule = Schedule(0., self.pace, 0., False, 0., (0., 0.), True)
        self.next_search = 0
        self.wait_until = 0.
        self.searches = self.blocked = self.waits = 0
        self.times = np.linspace(0., self.cfg["preview"]+5., 36)
        self.a, self.b = np.triu_indices(self.n, 1)

    def _lanes(self, f: Fix) -> tuple[Array, Array] | None:
        """Deploy early enough for the full train and release after tail passage."""
        chart, obs = self.chart, f.obstacles
        lead = float(self.columns[..., 0].max())
        horizon = self.cfg["preview"]
        gate = narrow = False
        if chart.gate:
            a, b = chart.gate
            gate = (a-f.center[0]-lead < horizon*self.pace+2. and f.p[:, 0].min() < b+1.)
            narrow = (gate and chart.half_width < max(f.radius)+.5
                      and self.phase >= .95 and a-f.p[:, 0].max() < 5.)
        t = approach_times(f, self.pace)
        active = ((obs[:, 0] > f.p[:, 0].min()-obs[:, 4]-1.4)
                  & (t < horizon+lead/np.maximum(.15, self.pace-obs[:, 2])+3.))
        if not gate and not np.any(active):
            return None
        choices = [0., self.schedule.lane]
        if active.any():
            y = obs[:, 1]+np.clip(t, 0., self.times[-1])*obs[:, 3]
            pad = max(f.radius)+self.margin+self.cfg["buffer"]+.19+obs[:, 4]
            pad += np.minimum(.85, abs(obs[:, 3])*(lead+1.)/self.pace)
            for sign in (1., -1.):
                choices.extend((y[active]+sign*pad[active]).tolist())
                choices.append(sign*(chart.half_width-max(f.radius)-.33))
        limit = max(0., chart.half_width-max(f.radius)-.23)
        lanes = np.unique(np.round(np.clip(choices, -limit, limit), 2))
        speeds = ([.963*self.cap] if narrow else
                  [self.pace, max(.28, .69*self.pace), min(.86*self.cap, 1.28*self.pace)])
        return lanes, np.asarray(speeds)

    def _chains(self, f: Fix, lanes: Array, speeds: Array, stopped: bool) -> tuple[Array, Array]:
        """Acceleration-limited translation and staged order transition [K,H,N,2]."""
        orders = [self.reverse] if self.phase > .001 else [False, True]
        parameters = np.array(np.meshgrid(lanes, speeds, orders)).reshape(3, -1).T
        goal, speed, reverse = parameters.T
        t = self.times[None, :]
        v0 = 0. if stopped else max(0., float(f.v[:, 0].mean()))
        dv = speed[:, None]-v0
        transition = np.minimum(t, abs(dv)/.28)
        axial = v0*t + np.sign(dv)*.14*transition**2 + dv*(t-transition)
        ramp = np.minimum(t, .37/.17)
        lateral = .085*ramp**2+.37*(t-ramp)
        lateral = self.bias + np.clip(goal[:, None]-self.bias, -lateral, lateral)
        q = np.minimum(1., self.phase + t*.100)
        start = staged(self.slots, self.columns[reverse.astype(int)], self.phase)
        target = self.columns[reverse.astype(int), None, :, :]
        # One transition value per node, broadcast over candidate orderings.
        shape = staged(self.slots, target, q)
        error = f.p-(f.center[0], self.bias)-start
        predicted = shape+error[:, None]*np.exp(-t[..., None, None]/1.6)
        predicted[..., 0] += f.center[0]+axial[..., None]
        predicted[..., 1] += lateral[..., None]
        return parameters, predicted

    def _search(self, f: Fix, lanes: Array, speeds: Array) -> Schedule:
        """Evaluate immediate and brake/wait root transitions on the same graph."""
        self.searches += 1
        margin = self.margin+self.cfg["buffer"]
        radius = f.radius[:, None]+f.obstacles[:, 4]+margin
        wait_cap = min(12., max(0., self.mission.deadline_ns/1e9-f.time-
                                (self.finish-f.center[0])/self.cap-4.))
        best: Schedule | None = None
        fallback: Schedule | None = None
        intervals = 0
        for stopped in (False, True):
            source, delay, wait = f, 0., wait_cap
            if stopped:
                # Brake before waiting. Waiting is allowed only in the first
                # continuous free interval of this stationary staging state.
                if wait <= .2 or not len(f.obstacles) or (best and best.cost < 2.):
                    break
                coast = max(0., float(f.v[:, 0].mean()))
                delay = .32+coast/.28
                t = np.linspace(0., delay, 9)
                advance = coast*t-.14*np.maximum(0., t-.32)**2
                path = np.tile(f.p, (1, len(t), 1, 1))
                path[0, :, :, 0] += advance[:, None]
                if not propagate(path, t, f.obstacles, radius, 0.)[0]:
                    break
                lo, hi = self.chart.bounds(path[..., 0], float(max(f.radius))+.12)
                if np.any((path[..., 1] < lo) | (path[..., 1] > hi)):
                    break
                position = path[0, -1]
                obs = f.obstacles.copy()
                obs[:, :2] += delay*obs[:, 2:4]
                source = Fix(position, np.zeros_like(f.v), f.yaw, f.rate, f.radius, obs,
                             position.mean(0), f.time+delay, f.index)
                stationary = np.stack([position, position])[None]
                windows = propagate(stationary, np.zeros(2), obs, radius, wait)[0]
                if not windows or windows[0][0] > 0.:
                    break
                wait = windows[0][1]
            parameters, paths = self._chains(source, lanes, speeds, stopped)
            lo, hi = self.chart.bounds(paths[..., 0], float(max(f.radius))+.13)
            banks = np.minimum(paths[..., 1]-lo, hi-paths[..., 1]).min(axis=(1, 2))
            rel = paths[:, :, self.a]-paths[:, :, self.b]
            dist = np.sqrt(chord_squared(rel[:, :-1], rel[:, 1:]).min(axis=(1, 2), initial=np.inf))
            clearance = np.minimum(banks, dist-self.peer)
            windows = propagate(paths, self.times, source.obstacles, radius, wait)
            intervals += sum(map(len, windows))
            if not stopped:
                # Elastic recovery retains the least deficient candidate when
                # an unexpected measurement invalidates every strict window.
                forecast = source.forecast(self.times)
                for j in range(len(source.obstacles)):
                    rel = paths-forecast[None, :, j, None, :]
                    gap = np.sqrt(chord_squared(rel[:, :-1], rel[:, 1:]))-radius[:, j]
                    clearance = np.minimum(clearance, gap.min(axis=(1, 2)))
            for k, (lane, speed, reverse) in enumerate(parameters):
                cost = (.18*lane**2+.14*(lane-self.schedule.lane)**2
                        + 3.6*((speed-self.pace)/self.pace)**2
                        + .20*(speed-self.schedule.speed)**2)
                # Include differential effort of the tied-rank ordering.
                order = self.columns[int(reverse)]
                cost += .015*float(np.sum((order[:, 0]-self.slots[:, 0])*self.slots[:, 1]))*lane
                duration = delay
                if not stopped:
                    penalty = float(cost) - 1000.*min(0., float(clearance[k]))
                    if fallback is None or penalty < fallback.cost:
                        fallback = Schedule(float(lane), float(speed), 0., bool(reverse), penalty,
                                            (0., 0.), False)
                if clearance[k] < -1e-9:
                    continue
                for left, right in windows[k]:
                    if not stopped and left > 0.:
                        break
                    idle = 0. if not stopped else math.ceil((delay+left+.12)/DT)*DT-delay
                    if idle > right:
                        continue
                    duration = delay+idle
                    score = float(cost) + .37*duration
                    if best is None or score < best.cost:
                        best = Schedule(float(lane), float(speed), duration, bool(reverse), score,
                                        (delay+left, delay+right), True)
                    break
        self.diagnostics.update(intervals=intervals)
        if best is not None:
            return best
        self.blocked += 1
        if fallback is None:
            raise ValueError("empty motion graph")
        return fallback

    def _plan(self, f: Fix) -> Array:
        options = self._lanes(f)
        if options is None:
            self.schedule = Schedule(0., self.pace, 0., self.reverse, 0., (0., 0.), True)
            self.next_search = f.index
            self.wait_until = 0.
        elif f.index >= self.next_search and f.time >= self.wait_until:
            self.schedule = self._search(f, *options)
            self.reverse = self.schedule.reverse
            self.next_search = f.index+5
            self.wait_until = f.time+self.schedule.departure
            self.waits += int(self.schedule.departure > 0.)
        self.diagnostics.update(searches=self.searches, blocked=self.blocked, waits=self.waits,
                                departure=self.schedule.departure, interval=self.schedule.interval,
                                lane=self.schedule.lane, reverse=self.reverse, serial=self.phase)
        if f.time < self.wait_until:
            return np.zeros_like(f.p)
        column = self.columns[int(self.reverse)]
        shape = staged(self.slots, column, self.phase)
        self.phase = follow(self.phase, float(options is not None), .100)
        new_shape = staged(self.slots, column, self.phase)
        lane = self.schedule.lane
        self.lateral = follow(self.lateral, float(np.clip(.58*(lane-self.bias), -.37, .37)), .17)
        bearing, curvature = self.chart.bend(float(f.center[0]))
        tangent = bearing+curvature*shape[:, 0]/2.
        speed = self.schedule.speed
        feed = (new_shape-shape)/DT + speed*np.column_stack((np.cos(tangent), np.sin(tangent)))
        feed[:, 1] += self.lateral
        error = shape+(f.center[0], self.bias)-f.p
        self.bias += self.lateral*DT
        command = feed+.63*error+.38*(feed-f.v)
        command[:, 0] = np.maximum(.20, command[:, 0])
        return bound(command, (.972 if speed > .94*self.cap else .90)*self.cap)

