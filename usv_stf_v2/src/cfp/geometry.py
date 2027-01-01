"""Labelled geometry and causal forecast supports for both layers.

Positions are row vectors [..., 2]. Formation maps act on *column* offsets.
All distances are in metres and every time passed to a forecast is absolute.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin, sqrt
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .interface import ChannelMap

Array = NDArray[np.float64]
Index = NDArray[np.intp]


def array2(values: ArrayLike, *, minimum: int = 1) -> Array:
    """Validate a finite [K,2] matrix."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < minimum or not np.isfinite(x).all():
        raise ValueError("expected a finite [K,2] matrix")
    return x


def norm(x: Array) -> Array:
    """Euclidean lengths of [...,2] vectors."""
    return np.hypot(x[..., 0], x[..., 1])


def dot(x: Array, y: Array) -> Array:
    return x[..., 0] * y[..., 0] + x[..., 1] * y[..., 1]


def cross(x: Array, y: Array) -> Array:
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def rotation(theta: float) -> Array:
    """CCW SO(2) matrix [2,2]."""
    c, s = cos(theta), sin(theta)
    return np.array(((c, -s), (s, c)))


def shape_map(theta: float, q: Sequence[float]) -> Array:
    """F=R(theta) A(q) in the upper triangular chart [2,2]."""
    a, b, d = q
    if a <= 0 or not np.isfinite((theta, a, b, d)).all():
        raise ValueError("use F directly at a singular first column")
    return rotation(theta) @ np.array(((a, b), (0.0, d)))


@dataclass(frozen=True, slots=True)
class Fit:
    """Centroid [2], map [2,2], independent Y [N-rank,2], residual Z [N,2]."""
    center: Array
    F: Array
    Y: Array
    Z: Array


@dataclass(frozen=True, slots=True)
class SignedOrder:
    """Preserve the signed double area of a registered non-collinear triple."""
    i: int
    j: int
    k: int
    sign: int
    minimum_m2: float = 0.0

    def __post_init__(self) -> None:
        if (len({self.i, self.j, self.k}) != 3 or min(self.i, self.j, self.k) < 0
                or self.sign not in (-1, 1) or not 0 <= self.minimum_m2 < np.inf):
            raise ValueError("invalid registered signed order")

    def margin(self, p: Array) -> Array:
        """Signed-order margins for [...,N,2] positions."""
        a = p[..., self.j, :] - p[..., self.i, :]
        b = p[..., self.k, :] - p[..., self.i, :]
        return self.sign * cross(a, b) - self.minimum_m2


@dataclass(frozen=True, slots=True)
class Recovery:
    """Affine fit and physical row/peer checks for one simultaneous instant."""
    ok: bool
    map_error: float
    residual_max_m: float
    residual_rms_m: float
    slot_max_m: float
    closest_pair: tuple[int, int]
    min_peer_m: float
    pair_count: int
    min_order_m2: float


class FleetGeometry:
    """One rank-revealing basis and all unordered physical pairs for any N."""

    def __init__(self, offsets: ArrayLike):
        p = array2(offsets, minimum=2)
        self.P0 = p - p.mean(0)
        self.n = len(p)
        self.B = np.column_stack((self.P0, np.ones(self.n)))
        u, s, vt = np.linalg.svd(self.B, full_matrices=True)
        self.rank = int(np.count_nonzero(s > max(self.B.shape) * np.finfo(float).eps * s[0]))
        self.Q_perp = u[:, self.rank:].copy()
        self._inverse = (vt[:self.rank].T / s[:self.rank]) @ u[:, :self.rank].T
        self.i, self.j = np.triu_indices(self.n, 1)
        for a in (self.P0, self.B, self.Q_perp, self._inverse, self.i, self.j):
            a.setflags(write=False)

    @property
    def y_shape(self) -> tuple[int, int]:
        return (self.n - self.rank, 2)

    def compose(self, center: ArrayLike, F: ArrayLike, Y: ArrayLike | None = None) -> Array:
        """Build labelled [N,2] rows. Residuals are outside the rotation."""
        c = np.asarray(center, dtype=float)
        f = np.asarray(F, dtype=float)
        y = np.zeros(self.y_shape) if Y is None else np.asarray(Y, dtype=float)
        if (c.shape != (2,) or f.shape != (2, 2) or y.shape != self.y_shape
                or not all(np.isfinite(a).all() for a in (c, f, y))):
            raise ValueError("expected c[2], F[2,2] and Y[N-rank,2]")
        return c + self.P0 @ f.T + self.Q_perp @ y

    def fit(self, p: ArrayLike) -> Fit:
        """Minimum-norm fit and orthogonal complement, including collinear layouts."""
        x = array2(p)
        if x.shape != self.P0.shape:
            raise ValueError("slot count mismatch")
        coef = self._inverse @ x
        y = self.Q_perp.T @ (x - x.mean(0))
        return Fit(x.mean(0), coef[:2].T, y, self.Q_perp @ y)

    def distances(self, p: Array) -> Array:
        """All simultaneous distances [..., N(N-1)/2] from [..., N,2]."""
        return norm(p[..., self.i, :] - p[..., self.j, :])

    def peer_limits(self, radii: Array, errors: Array, floor: float, margin: float = 0.0) -> Array:
        """Physical mission floor to eroded pair floors [N(N-1)/2], exactly once."""
        i, j = self.i, self.j
        return np.maximum(floor, radii[i] + radii[j] + margin) + errors[i] + errors[j]

    def recovery(self, actual: ArrayLike, target: ArrayLike, peer_floor: ArrayLike,
                 slot_limit: float = 0.30, residual_limit: float = 0.30,
                 orders: Sequence[SignedOrder] = ()) -> Recovery:
        """Require all labelled rows and all pairs in addition to reporting the fit."""
        p, goal = array2(actual), array2(target)
        fit, nominal = self.fit(p), self.fit(goal)
        distances = self.distances(p)
        k = int(distances.argmin())
        residual = norm(fit.Z)
        worst = float(norm(p - goal).max())
        minimum_order = min((float(order.margin(p)) for order in orders), default=np.inf)
        floor = np.broadcast_to(np.asarray(peer_floor, dtype=float), distances.shape)
        if np.any(floor < 0) or not np.isfinite(floor).all():
            raise ValueError("invalid peer floor")
        ok = bool(np.all(distances >= floor) and minimum_order >= 0
                  and worst <= slot_limit and residual.max() <= residual_limit)
        return Recovery(ok, float(np.linalg.norm(fit.F - nominal.F, ord=2)),
                        float(residual.max()), float(np.sqrt(np.mean(residual**2))), worst,
                        (int(self.i[k]), int(self.j[k])), float(distances[k]),
                        len(distances), minimum_order)


def polygon(vertices: ArrayLike, *, closed: bool = True) -> Array:
    """Validate a simple nondegenerate polygon or open centreline, return [K,2]."""
    p = array2(vertices, minimum=3 if closed else 2)
    if closed and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if closed and (len(p) < 3 or abs(cross(p, np.roll(p, -1, axis=0)).sum()) <= 1e-12):
        raise ValueError("empty polygon")
    q = np.vstack((p, p[0])) if closed else p
    a, b = q[:-1], q[1:]
    d = b - a
    if np.any(norm(d) <= 1e-10):
        raise ValueError("degenerate edge")
    following = np.roll(d, -1, axis=0)
    fold = (np.abs(cross(d, following)) <= 1e-12) & (dot(d, following) < 0)
    if (fold if closed else fold[:-1]).any():
        raise ValueError("reversing edge")
    # Reject non-adjacent edge intersections, including collinear overlap.
    for i in range(len(d) - 2):
        end = len(d) - int(closed and i == 0)
        sl = slice(i + 2, end)
        u = (cross(d[i], a[sl] - a[i]) * cross(d[i], b[sl] - a[i]) <= 0)
        v = (cross(d[sl], a[i] - a[sl]) * cross(d[sl], b[i] - a[sl]) <= 0)
        lo = np.maximum(np.minimum(a[i], b[i]), np.minimum(a[sl], b[sl]))
        hi = np.minimum(np.maximum(a[i], b[i]), np.maximum(a[sl], b[sl]))
        if np.any(u & v & np.all(lo <= hi, axis=1)):
            raise ValueError("self-intersecting chart")
    return p.copy()


def contains(poly: Array, xy: Array, *, boundary: bool = True) -> NDArray[np.bool_]:
    """Even-odd test for a simple polygon [K,2] and points [...,2]."""
    a, b = poly, np.roll(poly, -1, axis=0)
    d = b - a
    p = xy[..., None, :]
    area = cross(d, p - a)
    active = (a[:, 1] > p[..., 1]) != (b[:, 1] > p[..., 1])
    inside = np.count_nonzero(active & ((area > 0) == (d[:, 1] > 0)), axis=-1) % 2 == 1
    on = ((np.abs(area) <= 1e-12 * norm(d)) & (dot(p - a, p - b) <= 0)).any(axis=-1)
    return (inside | on) if boundary else (inside & ~on)


def edge_distances(poly: Array, points: Array) -> Array:
    """Distances to every finite edge [...,K], including vertex cases."""
    u = np.roll(poly, -1, axis=0) - poly
    q = points[..., None, :] - poly
    lam = np.clip(dot(q, u) / dot(u, u), 0, 1)
    return norm(q - lam[..., None] * u)


def connected_length(start: Array, end: Array, inner: Array,
                     exclusions: Sequence[Array] = ()) -> float:
    """Fraction of a ray in its first connected navigable component.

    Split at *every* edge intersection, including collinear endpoints. In a
    re-entrant channel the final endpoint alone does not determine visibility.
    """
    v = end - start
    length2 = float(v @ v)
    if not contains(inner, start) or any(contains(hole, start) for hole in exclusions):
        return 0.0
    if length2 == 0:
        return 1.0
    fractions = [0.0, 1.0]
    for poly in (inner, *exclusions):
        edge = np.roll(poly, -1, axis=0) - poly
        delta = poly - start
        det = cross(v, edge)
        mask = np.abs(det) > 1e-14
        denom = np.where(mask, det, 1.0)
        t, u = cross(delta, edge) / denom, cross(delta, v) / denom
        hits = mask & (u >= -1e-12) & (u <= 1 + 1e-12) & (t >= 0) & (t <= 1)
        fractions.extend(t[hits].tolist())
        collinear = ~mask & (np.abs(cross(delta, v)) <= 1e-12)
        if collinear.any():
            for e in (delta, delta + edge):
                fractions.extend(np.clip(dot(e[collinear], v) / length2, 0, 1).tolist())
    f = np.unique(fractions)
    midpoints = start + (0.5 * (f[:-1] + f[1:]))[:, None] * v
    valid = contains(inner, midpoints)
    for hole in exclusions:
        valid &= ~contains(hole, midpoints)
    return float(f[np.argmax(~valid)]) if not valid.all() else 1.0


class ChannelFrame:
    """Local chart anchored at centreline station zero. Angles are ENU radians."""

    def __init__(self, chart: ChannelMap):
        self.line = polygon(chart.centerline_en_m, closed=False)
        self.R = rotation(chart.channel_yaw_rad)
        self.zero = np.asarray(chart.channel_zero_en_m, dtype=float)
        self.outer, self.inner = polygon(chart.outer_en_m), polygon(chart.inner_en_m)
        self.holes = tuple(polygon(p) for p in chart.static_exclusions_en_m)
        if self.zero.shape != (2,) or not np.isfinite(self.zero).all() or not np.isfinite(self.R).all():
            raise ValueError("invalid channel origin or yaw")
        if (not contains(self.outer, self.inner).all() or
                any(connected_length(a, b, self.outer) < 1 - 1e-12
                    for a, b in zip(self.inner, np.roll(self.inner, -1, axis=0)))):
            raise ValueError("inner fence leaves the surveyed region")
        d = np.diff(self.line, axis=0)
        lengths = norm(d)
        self.lengths = lengths
        self.tangent = d / lengths[:, None]
        self.arc = np.r_[0.0, np.cumsum(lengths)]
        self.straight = bool(np.allclose(self.tangent, self.tangent[0], atol=1e-10, rtol=0))
        self.axes = np.array([self.tangent[0], (-self.tangent[0, 1], self.tangent[0, 0])]).T

    def local(self, en: ArrayLike) -> Array:
        """Survey ENU positions [...,2] to channel coordinates."""
        return (np.asarray(en, dtype=float) - self.zero) @ self.R

    def enu(self, local: ArrayLike) -> Array:
        return np.asarray(local, dtype=float) @ self.R.T + self.zero

    def at(self, station: ArrayLike, lateral: ArrayLike = 0.0) -> Array:
        """Piecewise arclength and left normal, including end continuations."""
        s, b = np.broadcast_arrays(station, lateral)
        j = np.clip(np.searchsorted(self.arc, s, side="right") - 1, 0, len(self.tangent) - 1)
        tangent = self.tangent[j]
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
        return self.line[j] + (s - self.arc[j])[..., None] * tangent + b[..., None] * normal

    def project(self, en: ArrayLike) -> Array:
        """Nearest (station, signed offset) [...,2]. Reject ambiguous feet at bends."""
        delta = np.asarray(en, dtype=float)[..., None, :] - self.line[:-1]
        s = np.clip(dot(delta, self.tangent), 0, self.lengths)
        rel = delta - s[..., None] * self.tangent
        dist = norm(rel)
        i = np.argmin(dist, axis=-1)
        idx = i[..., None]
        stations = s + self.arc[:-1]
        foot = np.take_along_axis(stations, idx, axis=-1)[..., 0]
        if np.any((dist <= dist.min(axis=-1, keepdims=True) + 1e-10)
                  & (np.abs(stations - foot[..., None]) > 1e-7)):
            raise ValueError("ambiguous projection onto the centreline")
        b = np.take_along_axis(cross(self.tangent, rel), idx, axis=-1)[..., 0]
        return np.stack((foot, b), axis=-1)


def eroded_bank(bank: ArrayLike, x: ArrayLike, erosion: ArrayLike, *, upper: bool) -> Array:
    """Exact disk support F_e at stations [...], on a piecewise-linear bank [K,2].

    For each edge minimize the line minus the circle at the stationary
    abscissa clipped to its active interval. Reflect a lower bank. Vertical
    edges contribute their endpoint extrema. End walls are checked separately.
    """
    vertices = array2(bank, minimum=2)
    sign = 1 if upper else -1
    X, E = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(erosion, dtype=float))
    if not np.isfinite(X).all() or not np.isfinite(E).all() or np.any(E < 0):
        raise ValueError("invalid erosion")
    x0, y0 = vertices[:-1].T
    dx, dy = np.diff(vertices, axis=0).T
    slope = sign * dy / np.where(dx == 0, 1.0, dx)
    low = np.maximum(np.minimum(x0, x0 + dx) - X[..., None], -E[..., None])
    high = np.minimum(np.maximum(x0, x0 + dx) - X[..., None], E[..., None])
    z = np.clip(-E[..., None] * slope / np.hypot(1.0, slope), low, high)
    y = sign * y0 + slope * (X[..., None] + z - x0)
    y = np.where(dx == 0, np.minimum(sign * y0, sign * (y0 + dy)), y)
    value = y - np.sqrt(np.maximum(0, E[..., None] ** 2 - z**2))
    return sign * np.min(np.where(low <= high, value, np.inf), axis=-1)


def chord_distance(start: Array, end: Array) -> Array:
    """Minimum distance of synchronous relative chords [...,2] to the origin."""
    d = end - start
    denom = dot(d, d)
    t = np.clip(-dot(start, d) / np.where(denom > 0, denom, 1.0), 0.0, 1.0)
    return norm(start + t[..., None] * d)


@dataclass(frozen=True, slots=True)
class DiskTube:
    """CV centre and deterministic error disk from one delivered acquisition."""
    track_id: str
    position: Array
    velocity: Array
    epoch_s: float
    radius_m: float
    eps_position_m: float
    eps_velocity_mps: float
    acceleration_mps2: float = 0.0
    clock_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("position", "velocity"):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if a.shape != (2,) or not np.isfinite(a).all():
                raise ValueError("invalid track vector")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        values = (self.epoch_s, self.radius_m, self.eps_position_m, self.eps_velocity_mps,
                  self.acceleration_mps2, self.clock_s)
        if not np.isfinite(values).all() or min(values) < 0 or self.radius_m <= 0:
            raise ValueError("invalid track support")

    def center(self, t: ArrayLike) -> Array:
        """Centres [...,2] at absolute epochs [...]."""
        h = np.asarray(t, dtype=float) - self.epoch_s
        if np.any(h < -1e-12):
            raise ValueError("forecast before acquisition")
        return self.position + h[..., None] * self.velocity

    def uncertainty(self, t: ArrayLike) -> Array:
        """R_o, excluding the physical hull and mission margin."""
        elapsed = np.asarray(t, dtype=float) - self.epoch_s
        if np.any(elapsed < -1e-12):
            raise ValueError("negative forecast age")
        h = np.maximum(0.0, elapsed) + self.clock_s
        return (self.eps_position_m + self.eps_velocity_mps * h + 0.5 * self.acceleration_mps2 * h**2
                + self.clock_s * hypot(*self.velocity))


@dataclass(frozen=True, slots=True)
class RectangleTube:
    """Delayed braking. Face arrays [2,2] ordered (lower,upper) x (east,north)."""
    track_id: str
    intercept: Array
    slope: Array
    epoch_s: float
    radius_m: float

    def __post_init__(self) -> None:
        for name in ("intercept", "slope"):
            a = np.array(getattr(self, name), copy=True, dtype=float)
            if a.shape != (2, 2) or not np.isfinite(a).all():
                raise ValueError("invalid rectangular envelope")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if (not 0 < self.radius_m < np.inf or not 0 <= self.epoch_s < np.inf
                or np.any(self.slope[1] < self.slope[0])):
            raise ValueError("invalid envelope radius, epoch or slopes")
        faces = self.faces(self.epoch_s)
        if np.any(faces[0] > faces[1]):
            raise ValueError("empty rectangle")

    def faces(self, t: ArrayLike) -> Array:
        """Containing boxes [...,2,2] with an absolute time for each."""
        times = np.asarray(t, dtype=float)
        if np.any(times < self.epoch_s - 1e-12):
            raise ValueError("rectangle before its last fix")
        return self.intercept + times[..., None, None] * self.slope

    @classmethod
    def from_fixes(cls, track_id: str, fixes: ArrayLike, radius_m: float, epsilon_p: float,
                   epsilon_v: float, delay_displacement_m: float) -> RectangleTube:
        """Causal [K,5] rows (capture_s, east, north, vE, vN) with CV before cutoff.

        Intersect every velocity observation and every two-fix velocity bound.
        Eastward delayed displacement is added only to the upper east face.
        """
        a = np.asarray(fixes, dtype=float)
        errors = (epsilon_p, epsilon_v, delay_displacement_m)
        if (a.ndim != 2 or a.shape[1] != 5 or not len(a) or not np.isfinite(a).all()
                or not np.isfinite(errors).all() or min(errors) < 0
                or a[0, 0] < 0 or np.any(np.diff(a[:, 0]) <= 0)):
            raise ValueError("invalid or unordered fixes")
        t, p, v = a[:, 0], a[:, 1:3], a[:, 3:]
        lower, upper = v.max(0) - epsilon_v, v.min(0) + epsilon_v
        if len(t) > 1:
            i, j = np.triu_indices(len(t), 1)
            dt = (t[j] - t[i])[:, None]
            delta = p[j] - p[i]
            lower = np.maximum(lower, ((delta - 2 * epsilon_p) / dt).max(0))
            upper = np.minimum(upper, ((delta + 2 * epsilon_p) / dt).min(0))
        if np.any(lower > upper + 1e-12):
            raise ValueError("inconsistent pre-cutoff velocity")
        lower = np.nextafter(np.minimum(lower, upper), -np.inf)
        upper = np.nextafter(upper, np.inf)
        west = (p - lower * t[:, None]).max(0) - epsilon_p - 1e-10
        east = (p - upper * t[:, None]).min(0) + epsilon_p + 1e-10
        east[0] += delay_displacement_m
        return cls(track_id, np.stack((west, east)), np.stack((lower, upper)), float(t[-1]), radius_m)


Tube = DiskTube | RectangleTube


@dataclass(frozen=True, slots=True)
class StripWindow:
    """T4 eroded centre contract. Staging is free, with no in-window recovery."""
    duration_s: float
    entry_s: tuple[float, float] | None
    positions: Array
    affine: bool

    @property
    def span_m(self) -> float:
        return float(np.ptp(self.positions[:, 0]))


def strip_window(arms: int, width_m: float, length_m: float, peer_m: float,
                 speed_mps: float, opening_s: float, *, affine: bool) -> StripWindow:
    """Sharp closed ticket interval and labelled [2k+1,2] witness for an equal-step V."""
    d, w, k = peer_m, width_m, arms
    if (type(k) is not int or k < 1 or not np.isfinite((d, w, length_m, speed_mps, opening_s)).all()
            or d <= 0 or not 0 < w <= sqrt(3) * d / 2 or speed_mps <= 0 or opening_s < 0):
        raise ValueError("outside the eroded strip theorem")
    if length_m < 2 * sqrt((k*d)**2 - w**2):
        raise ValueError("strip too short for the simultaneous occupancy bound")
    step = sqrt(d*d - (w / (k if affine else 1)) ** 2)
    j = np.arange(-k, k + 1)
    y = w * (np.abs(j) / k - 0.5) if affine else 0.5 * w * (-1.0) ** (j + k)
    p = np.column_stack(((j - k) * step, y))
    duration = (length_m + 2 * k * step) / speed_mps
    interval = None if opening_s < duration else (0.0, opening_s - duration)
    return StripWindow(duration, interval, p, affine)


def monotone_banks(outer_local: Array) -> tuple[Array, Array] | None:
    """Extract the two x-monotone banks of a simple chart, or decline reduction."""
    p = outer_local
    q = np.roll(p, -1, axis=0)
    chains = []
    for sign in (-1, 1):
        mask = sign*(q[:, 0]-p[:, 0]) > 1e-10
        if not mask.any():
            return None
        a, b = (p[mask], q[mask]) if sign > 0 else (q[mask], p[mask])
        order = np.argsort(a[:, 0])
        a, b = a[order], b[order]
        if (np.max(np.abs(a[0, 0]-p[:, 0].min())) > 1e-8
                or np.max(np.abs(b[-1, 0]-p[:, 0].max())) > 1e-8
                or not np.allclose(a[1:, 0], b[:-1, 0], rtol=0, atol=1e-8)):
            return None
        chain = [a[0]]
        for left, right in zip(a, b):
            if norm(chain[-1]-left) > 1e-9:
                chain.append(left)
            chain.append(right)
        chains.append(np.array(chain))
    chains.sort(key=lambda line: float(np.interp(p[:, 0].mean(), line[:, 0], line[:, 1])))
    return chains[0], chains[1]


def centroid_band(stations: ArrayLike, slots: Array, erosion: Array,
                  banks: tuple[Array, Array]) -> tuple[Array, Array]:
    """Exact necessary/transverse bank band [...] of a fixed [N,2] layout."""
    x = np.asarray(stations, dtype=float)[..., None]+slots[:, 0]
    low = eroded_bank(banks[0], x, erosion, upper=False)-slots[:, 1]
    high = eroded_bank(banks[1], x, erosion, upper=True)-slots[:, 1]
    return low.max(axis=-1), high.min(axis=-1)


def bank_outer_bound(bank: Array, center_x: float, dx: float, erosion: float, *,
                     upper: bool) -> float:
    """Outward bound valid over [center_x-dx,center_x+dx] using z=0 in F_e."""
    if dx < 0 or erosion < 0 or center_x-dx < bank[0, 0] or center_x+dx > bank[-1, 0]:
        raise ValueError("station cell outside the bank")
    inside = np.abs(bank[:, 0]-center_x) <= dx
    heights = np.interp((center_x-dx, center_x+dx), bank[:, 0], bank[:, 1])
    values = np.r_[heights, bank[inside, 1]]
    return float(values.max()-erosion if upper else values.min()+erosion)
