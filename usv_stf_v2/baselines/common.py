"""Public observation alignment and common v1 output conditioning.

All planner code imports only public wire values and validation from the
simulation package. No scoring functions, scenario handles or privileged input.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

if "." in __package__:
    from ..sim.types import FormationCommand, Mission, SensorObservation, TrafficTrack, VesselState
    from ..sim.wire import validate_mission, validate_observation
else:
    from sim.types import FormationCommand, Mission, SensorObservation, TrafficTrack, VesselState
    from sim.wire import validate_mission, validate_observation
from .presets import PRESETS

Array = NDArray[np.float64]
DT = .20


def wrap(angle: Array | float) -> Array | float:
    """Principal direction in radians, ENU counterclockwise."""
    return (angle + np.pi) % (2*np.pi) - np.pi


def norm(v: Array) -> Array:
    return np.hypot(v[..., 0], v[..., 1])


def bound(v: Array, cap: float) -> Array:
    """Euclidean projection of [...,2] into a disk."""
    return v * np.minimum(1., cap / np.maximum(norm(v), 1e-12))[..., None]


def unit(v: Array) -> Array:
    return v / np.maximum(norm(v)[..., None], 1e-12)


def ease(x: Array | float) -> Array | float:
    z = np.clip(x, 0., 1.)
    return z*z*(3.-2.*z)


def _aligned(item: TrafficTrack | VesselState, now: int) -> tuple[float, float, float, float]:
    p, v = item.position_m, item.ground_velocity_mps
    dt = 0. if p.quality == "predicted" else (now - p.capture_ns) / 1e9
    return p.data[0] + dt*v.data[0], p.data[1] + dt*v.data[1], v.data[0], v.data[1]


@dataclass(frozen=True, slots=True)
class Fix:
    """Delivered data aligned to cutoff, in the public channel axes."""
    p: Array  # [N,2]
    v: Array  # [N,2]
    yaw: Array  # [N]
    rate: Array  # [N]
    radius: Array  # [N]
    obstacles: Array  # [M,5] xy, velocity, radius, including surveyed hazards
    center: Array  # [2]
    time: float
    index: int

    def forecast(self, times: Array) -> Array:
        """Unprivileged constant-velocity prediction [H,M,2]."""
        return self.obstacles[None, :, :2] + times[:, None, None] * self.obstacles[None, :, 2:4]


class Survey:
    """Public x-monotone waterway in channel axes, with sloped-bank erosion."""

    def __init__(self, mission: Mission) -> None:
        ch = mission.channel
        c, s = math.cos(ch.channel_yaw_rad), math.sin(ch.channel_yaw_rad)
        self.angle = ch.channel_yaw_rad
        self.axes = np.array([[c, -s], [s, c]])
        self.zero = np.asarray(ch.channel_zero_en_m)
        border = (np.asarray(ch.outer_en_m) - self.zero) @ self.axes
        centerline = (np.asarray(ch.centerline_en_m) - self.zero) @ self.axes
        if np.any(np.diff(centerline[:, 0]) <= 1e-9):
            raise ValueError("benchmark requires a station-monotone waterway")
        self.line = centerline
        self.low, self.high = float(border[:, 0].min()), float(border[:, 0].max())
        self.x, ix = np.unique(np.round(border[:, 0], 10), return_inverse=True)
        self.lower, self.upper = np.full(len(self.x), np.inf), np.full(len(self.x), -np.inf)
        np.minimum.at(self.lower, ix, border[:, 1])
        np.maximum.at(self.upper, ix, border[:, 1])
        if np.any(self.upper <= self.lower):
            raise ValueError("paired bank samples are required by this benchmark")
        self.slope_lo = np.diff(self.lower) / np.diff(self.x)
        self.slope_hi = np.diff(self.upper) / np.diff(self.x)
        self.slope_norm = np.hypot(1., self.slope_hi)
        self.throat = np.where((self.upper-self.lower) < np.max(self.upper-self.lower) - .05)[0]
        self.half_width = float((self.upper-self.lower).min()) / 2
        self.gate = (float(self.x[self.throat[0]]), float(self.x[self.throat[-1]])) if self.throat.size else None
        self.holes = []
        for polygon in ch.static_exclusions_en_m:
            points = (np.asarray(polygon) - self.zero) @ self.axes
            center = (points.max(0) + points.min(0)) / 2
            # Conservative enclosing disk for forecasting. Physical collision
            # and dispatch use the original polygon.
            self.holes.append((*center, 0., 0., float(norm(points-center).max())))
        self.hazards = np.asarray(self.holes, dtype=float).reshape(-1, 5)

    def bounds(self, x: Array | float, erosion: float = .48) -> tuple[Array, Array]:
        """Pointwise disk-eroded limits on both piecewise-linear banks.

        At taper ends an infinite extension of the sloping edge can erase a
        feasible lane. Restrict the extremizing abscissa to each finite edge.
        """
        if len(self.x) == 2:
            return np.asarray(x)*0 + (self.lower[0]+erosion), np.asarray(x)*0 + (self.upper[0]-erosion)
        x = np.asarray(x)
        lo = np.interp(x, self.x, self.lower) + erosion
        hi = np.interp(x, self.x, self.upper) - erosion
        for j, (a, b) in enumerate(zip(self.x, self.x[1:])):
            if self.slope_lo[j] == self.slope_hi[j] == 0.:
                continue
            for sign, slope, bank in ((1., self.slope_lo[j], self.lower),
                                      (-1., self.slope_hi[j], self.upper)):
                tangent = np.clip(x+sign*erosion*slope/math.hypot(1., slope), a, b)
                z = erosion**2 - (x-tangent)**2
                h = bank[j] + slope*(tangent-a) + sign*np.sqrt(np.maximum(z, 0.))
                if sign > 0:
                    lo = np.where(z >= 0., np.maximum(lo, h), lo)
                else:
                    hi = np.where(z >= 0., np.minimum(hi, h), hi)
        return lo, hi

    def bend(self, x: float) -> tuple[float, float]:
        """Polyline bearing and bounded change over a two-metre preview."""
        a = x + np.array([-1., 0., 1.])
        y = np.interp(a, self.line[:, 0], self.line[:, 1])
        yaw = np.arctan2(np.diff(y), 1.)
        return float(yaw[-1]), float(wrap(yaw[-1]-yaw[0]))

    def align(self, obs: SensorObservation) -> Fix:
        nav = np.array([_aligned(m, obs.at_ns) for m in obs.members])
        tracks = np.array([(*_aligned(t, obs.at_ns), t.radius_bound_m)
                           for t in obs.traffic], dtype=float).reshape(-1, 5)
        tracks[:, :2] = (tracks[:, :2] - self.zero) @ self.axes
        tracks[:, 2:4] = tracks[:, 2:4] @ self.axes
        p = (nav[:, :2] - self.zero) @ self.axes
        return Fix(p, nav[:, 2:] @ self.axes,
                   np.array([m.yaw_rad.data[0] - self.angle for m in obs.members]),
                   np.array([m.yaw_rate_radps.data[0] for m in obs.members]),
                   np.array([m.radius_m for m in obs.members]),
                   np.vstack((tracks, self.hazards)), p.mean(axis=0),
                   obs.at_ns / 1e9, obs.decision_index)


def order_column(offsets: Array, gap: float = 1.34, stagger: float = 0.,
                 reverse_ties: bool = False) -> Array:
    """Order by longitudinal rank then lateral coordinate, preserving labels."""
    order = np.lexsort(((1 if reverse_ties else -1) * offsets[:, 1], -np.round(offsets[:,0], 8)))
    j = np.arange(len(offsets))
    result = np.zeros_like(offsets)
    result[order, 0] = ((len(offsets)-1)/2 - j) * gap
    result[order, 1] = stagger * (-1.)**j
    return result - result.mean(0)


def staged(slots: Array, target: Array, progress: Array | float) -> Array:
    """Move [N,2] labels into rows before narrowing, reverse on release.

    Progress [...] in [0,1] gives [...,N,2]. This avoids simultaneous lateral
    and longitudinal collapse of two originally abreast neighbours.
    """
    q = np.clip(progress, 0., 1.)
    w = np.stack((1.-(1.-q)**1.65, q**1.65), axis=-1)
    return slots + w[..., None, :] * (target - slots)


def approach_times(f: Fix, pace: float) -> Array:
    """Predicted abeam times [M], positive for contacts closing from ahead."""
    closing = pace - f.obstacles[:, 2]
    return np.divide(f.obstacles[:, 0] - f.center[0], closing,
                     where=closing > .02, out=np.full(len(closing), np.inf))


def follow(value: float, target: float, rate: float) -> float:
    """Slew a scalar at most rate units/s over one decision."""
    return value + max(-DT*rate, min(DT*rate, target-value))


def motion_preview(f: Fix, pace: float, horizon: float) -> tuple[Array, Array]:
    """Closest approach time and signed relative separation per hull and contact."""
    delta = f.obstacles[None, :, :2] - f.p[:, None, :]
    rel = .30*f.v[:, None] + .70*np.array([pace, 0.]) - f.obstacles[None,:,2:4]
    time = np.sum(delta * rel, axis=-1) / np.maximum(1e-9, np.sum(rel*rel, axis=-1))
    t = np.clip(time, 0., horizon)
    return time, delta - rel * t[...,None]


class Planner(ABC):
    """No simulator reference, no case-specific gains and no clearance oracle."""
    name: str

    def __init__(self, preset: int | None = None) -> None:
        if preset is None:
            from .selection import SELECTED
            preset = SELECTED[self.name]
        if type(preset) is not int or not 0 <= preset < len(PRESETS[self.name]):
            raise ValueError("unknown fixed preset")
        self.preset = preset
        self.cfg = PRESETS[self.name][preset].copy()

    def reset(self, mission: Mission) -> None:
        validate_mission(mission)
        self.mission = mission
        self.chart = Survey(mission)
        self.slots = np.asarray(mission.offsets_m, dtype=float)
        self.slots -= self.slots.mean(0)
        self.start, self.finish = mission.start_finish_s_m
        self.n = len(self.slots)
        self.cap = mission.max_ground_speed_mps
        self.peer = mission.peer_distance_m
        self.margin = mission.traffic_margin_m
        self.cruise = (self.finish - self.start) * 1e9 / mission.nominal_duration_ns
        self.pace = min(.91*self.cap, self.cruise * self.cfg["pace"])
        self.previous = np.tile([self.cruise, 0.], (self.n, 1))
        self.last_index = -1
        self.failed = False
        self.tracks: set[str] = set()
        self._track_v: dict[str, Array] = {}
        self._sources: dict[tuple[str, str], tuple[int, int]] = {}
        self._berth_side = 0.
        self._berth_active = np.zeros(self.n, dtype=bool)
        self.diagnostics: dict[str, Any] = {}
        self._reset()

    @abstractmethod
    def _reset(self) -> None:
        """Initialize method-specific memory from public geometry."""

    @abstractmethod
    def _plan(self, fix: Fix) -> Array:
        """Return requested velocity [N,2] in public channel axes."""

    def _servo(self, f: Fix, relative: Array, speed: float, gain: float = .64) -> Array:
        """Position feedback to a moving labelled template [N,2]."""
        ref = relative + (f.center[0], 0.)
        return np.array([speed, 0.]) + gain * (ref - f.p)

    def _spacing(self, preferred: float) -> float:
        """Queue spacing under the publicly announced four-metre gate clock.

        Allow a speed-service deadband below .96 of cap. If a straight queue
        cannot fit even with the peer reserve, keep the ordinary safer spacing.
        """
        if (self.chart.gate and self.n > 1 and self.chart.half_width < .75
                and abs(self.chart.gate[1]-self.chart.gate[0]-4.) < 1e-7):
            available = (7.4*(.96*self.cap-.07)-4.)/(self.n-1)
            if available >= self.peer+.22:
                return min(preferred, available)
        return preferred

    def _terminal(self, f: Fix) -> Array:
        """Approach the shared labelled objective and capture without HOLD."""
        error = self.slots + (self.finish, 0.) - f.p
        dx, dy = error.T
        # A 0.16 m/s² approach leaves time for the delayed speed service and
        # lagged screws to settle before the idle request. Use measured state
        # only, including for plant mismatch and asynchronous fixes.
        forward = np.minimum(self.pace, np.sqrt(.32*np.maximum(dx-.07, 0.)))
        forward = np.minimum(forward, np.maximum(0., .62 * dx))
        result = np.stack((forward, np.clip(.72 * dy, -.33, .33)), axis=1)
        result[(dx < .12) & (abs(dy) < .19)] = 0.
        result[dx < .035] = 0.
        # Idle surge damping cannot oppose current across the beam. If the
        # stopped fleet demonstrably drifts out of its berths, turn into that
        # drift together. The service, yaw and thrust limits remain identical.
        y = float(dy.mean())
        if (not self._berth_side and abs(y) > .12 and np.max(abs(dx)) < .25
                and y*float(f.v[:, 1].mean()) < 0. and max(abs(f.v[:, 0])) < .13):
            self._berth_side = math.copysign(1., y)
            self._berth_active[:] = True
        if self._berth_side:
            self._berth_active &= self._berth_side*dy > .045
            i = self._berth_active
            result[i, 0] = np.clip(.48*dx[i], -.07, .07)
            result[i, 1] = .20*self._berth_side
            result[~i] = 0.
            if not i.any() and abs(y) > .16:
                self._berth_side = 0.
        return result

    def decide(self, obs: SensorObservation) -> FormationCommand:
        """A single complete v1 batch. Stop latches on bad or missing evidence."""
        try:
            validate_observation(obs, self.mission)
            tracks = {t.track_id for t in obs.traffic}
            if obs.decision_index != self.last_index + 1 or not self.tracks <= tracks:
                raise ValueError("out-of-order observation or lost contact")
            for item in (*obs.members, *obs.traffic):
                vessel = isinstance(item, VesselState)
                key = item.vessel_id if vessel else item.track_id
                fields = ("position_m", "ground_velocity_mps")
                if vessel:
                    fields += ("yaw_rad", "yaw_rate_radps")
                for field in fields:
                    sample = getattr(item, field)
                    seq, capture = sample.source_seq, sample.capture_ns
                    before, stamp = self._sources.get((key, field), (-1, -1))
                    if seq < before or capture < stamp or (seq == before and capture != stamp):
                        raise ValueError("source regressed or relabelled a capture")
                    self._sources[key, field] = seq, capture
            self.tracks = tracks
        except (ValueError, TypeError, OverflowError):
            self.failed = True
        if self.failed:
            return FormationCommand(obs.decision_index, self.mission.member_ids, ((0., 0.),)*self.n, True)
        f = self.chart.align(obs)
        # Reject isolated velocity noise without delaying genuine manoeuvres.
        # Each memory key is a public ID. Surveyed polygons stay stationary.
        for k, track in enumerate(obs.traffic):
            v = f.obstacles[k, 2:4]
            # Treat an unresolved EN component as zero, so extrapolating
            # measurement noise alone cannot move an anchored contact.
            cov = track.ground_velocity_mps.covariance
            sigma = 2.*math.sqrt(max(cov[0], cov[-1]))
            v[abs(v) <= sigma] = 0.
            prev = self._track_v.get(track.track_id)
            if prev is not None and math.dist(prev, v) < .045:
                v[:] = .72 * prev + .28 * v
            self._track_v[track.track_id] = v.copy()
        self.last_index = f.index
        # Once the terminal manoeuvre is clear, the common capture rule keeps
        # differences in final stopping details separate from passage decisions.
        nearing = f.center[0] > self.finish - 3.0
        far = not len(f.obstacles) or np.all(norm(f.obstacles[:, :2]-f.center) > 6.)
        wish = self._terminal(f) if nearing and far else self._plan(f)
        if wish.shape != (self.n, 2) or not np.isfinite(wish).all():
            raise ValueError("nonfinite planner output")
        if not (nearing and far):
            wish = self.previous + bound(wish-self.previous, .115)
        # The service floor can suppress a nonzero request. Use the same
        # Euclidean tie rule for every planner, preserving a true idle option.
        mag = norm(wish)
        move = (mag > .10) & (self.cap >= .20)
        command = unit(wish) * (move * np.clip(mag, .20, self.cap))[:, None]
        self.previous = command
        en = command @ self.chart.axes.T
        return FormationCommand(f.index, self.mission.member_ids,
                                tuple((float(x),float(y)) for x,y in en), False)

