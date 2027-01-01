"""Piecewise Hermite construction and continuous, all-hull inner checks.

A witness is a reference in the public map. Protection of physical execution
additionally requires the declared tracking, latency, and forecast premises.
The verifier never upgrades a sampled replay to a deterministic error bound.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb, hypot, pi, sqrt
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .geometry import (Array, DiskTube, FleetGeometry, RectangleTube, SignedOrder, Tube,
                       array2, contains, cross, dot, edge_distances, norm)

CheckBudget = Callable[[], None]


def _bernstein(degree: int, z: Array) -> Array:
    """Basis [K,degree+1] for K local coordinates."""
    return np.stack([comb(degree, j)*z**j*(1-z)**(degree-j) for j in range(degree+1)], axis=-1)


def _halves(degree: int) -> Array:
    """Exact dyadic de Casteljau restriction matrices [2,d+1,d+1]."""
    left = np.zeros((degree+1, degree+1))
    for i in range(degree+1):
        left[i, :i+1] = [comb(i, j)/2**i for j in range(i+1)]
    return np.stack((left, left[::-1, ::-1]))


_HALF = _halves(5)
_MID = {d: _bernstein(d, np.array(.5)) for d in (3, 4, 5)}
_GRAM = np.array([[comb(3, i)*comb(3, j)/(7*comb(6, i+j)) for j in range(4)]
                  for i in range(4)])
_NODES = np.arange(6)/5


def hermite_controls(p: Array, v: Array, h: Array, a: Array | None = None) -> Array:
    """Endpoint rows [S,2,N,2] to quintic Bernstein controls [S,6,N,2].

    With no acceleration input, degree-elevate the unique cubic Hermite.
    Independent endpoint accelerations permit a piecewise C1 brake.
    """
    if (p.ndim != 4 or p.shape[1] != 2 or p.shape[3] != 2 or v.shape != p.shape
            or (a is not None and a.shape != p.shape) or h.shape != (len(p),)
            or np.any(h <= 0)):
        raise ValueError("Hermite input shape or duration")
    d = h[:, None, None]
    p0, p1, v0, v1 = p[:, 0], p[:, 1], v[:, 0], v[:, 1]
    if a is None:
        a0 = 6*(p1-p0)/d**2 - (4*v0+2*v1)/d
        a1 = 6*(p0-p1)/d**2 + (2*v0+4*v1)/d
    else:
        a0, a1 = a[:, 0], a[:, 1]
    return np.stack((p0, p0+d*v0/5, p0+2*d*v0/5+d*d*a0/20,
                     p1-2*d*v1/5+d*d*a1/20, p1-d*v1/5, p1), axis=1)


@dataclass(frozen=True, slots=True)
class Trajectory:
    """Absolute knots [S+1] and ENU quintic controls [S,6,N,2] for labelled hulls."""
    times: Array
    controls: Array

    def __post_init__(self) -> None:
        t, p = np.asarray(self.times, dtype=float), np.asarray(self.controls, dtype=float)
        if (p.ndim != 4 or not len(p) or p.shape[1] != 6 or p.shape[-1] != 2 or not p.shape[2]
                or t.shape != (len(p)+1,) or not np.isfinite(t).all()
                or not np.isfinite(p).all() or np.any(np.diff(t) <= 0)):
            raise ValueError("invalid trajectory")
        if len(p) > 1:
            h = np.diff(t)[:, None, None]
            v0 = 5*(p[:, 1]-p[:, 0])/h
            v1 = 5*(p[:, -1]-p[:, -2])/h
            if (np.max(np.abs(p[:-1, -1]-p[1:, 0])) > 1e-9
                    or np.max(np.abs(v1[:-1]-v0[1:])) > 1e-8):
                raise ValueError("reference must be C1")
        t.setflags(write=False)
        p.setflags(write=False)
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "controls", p)

    @classmethod
    def from_jets(cls, t: ArrayLike, p: Array, v: Array, a: Array | None = None) -> Trajectory:
        """Generate from times [K] and full position/velocity/optional acceleration [K,N,2]."""
        times = np.asarray(t, dtype=float)
        pairs = np.column_stack((np.arange(len(times)-1), np.arange(1, len(times))))
        return cls(times, hermite_controls(p[pairs], v[pairs], np.diff(times),
                                          None if a is None else a[pairs]))

    @property
    def start_s(self) -> float:
        return float(self.times[0])

    @property
    def expiry_s(self) -> float:
        return float(self.times[-1])

    def at(self, t: ArrayLike, derivative: int = 0) -> Array:
        """Evaluate ENU [...,N,2]. No implicit extrapolation past coverage."""
        x = np.asarray(t, dtype=float)
        if (derivative not in (0, 1, 2) or not np.isfinite(x).all()
                or x.min() < self.times[0]-1e-10 or x.max() > self.times[-1]+1e-10):
            raise ValueError("outside trajectory or unsupported derivative")
        tt = x.ravel()
        i = np.clip(np.searchsorted(self.times, tt, side="right")-1, 0, len(self.controls)-1)
        h = self.times[i+1]-self.times[i]
        z = np.clip((tt-self.times[i])/h, 0, 1)
        p = self.controls[i]
        for j in range(derivative):
            p = np.diff(p, axis=1)*((5-j)/h)[:, None, None, None]
        value = np.einsum("ij,ijnd->ind", _bernstein(5-derivative, z), p)
        return value.reshape((*x.shape, *p.shape[2:]))

    def restrict(self, begin: float, end: float | None = None) -> Trajectory:
        """Restrict exactly by de Casteljau, preserving one-sided jets at every join."""
        end = self.expiry_s if end is None else end
        if not self.start_s <= begin < end <= self.expiry_s:
            raise ValueError("invalid coverage interval")
        t = np.r_[begin, self.times[(self.times > begin) & (self.times < end)], end]
        ids = np.searchsorted(self.times, t[:-1], side="right")-1
        p = self.controls[ids].copy()
        for k in {0, len(p)-1}:
            left, right = self.times[ids[k]:ids[k]+2]
            if t[k] > left:
                z = (t[k]-left)/(right-left)
                for i in range(5):
                    p[k, :5-i] = (1-z)*p[k, :5-i] + z*p[k, 1:6-i]
                left = t[k]
            if t[k+1] < right:
                z = (t[k+1]-left)/(right-left)
                for i in range(5):
                    p[k, i+1:] = (1-z)*p[k, i:-1] + z*p[k, i+1:]
        return Trajectory(t, p)

    def energy(self) -> float:
        """Exact polynomial integral of the sum of squared vector accelerations."""
        h = np.diff(self.times)
        a = np.diff(self.controls, n=2, axis=1)*(20/h**2)[:, None, None, None]
        return float(np.einsum("kind,ij,kjnd,k->", a, _GRAM, a, h))

    def same_prefix(self, other: Trajectory, through: float) -> bool:
        """Compare full polynomials on a common refinement up to the split."""
        if self.start_s != other.start_s or through > min(self.expiry_s, other.expiry_s):
            return False
        knots = np.unique(np.r_[self.times[self.times < through],
                                 other.times[other.times < through], through])
        if len(knots) < 2:
            return bool(np.allclose(self.at(through), other.at(through), rtol=0, atol=1e-10))
        t = (knots[:-1, None]+np.diff(knots)[:, None]*_NODES).ravel()
        return bool(np.allclose(self.at(t), other.at(t), rtol=0, atol=1e-10))


@dataclass(frozen=True, slots=True)
class _Motion:
    start: float
    end: float
    change: Array
    kind: str
    angle: float = 0.


class MotionBuilder:
    """Integrate simultaneous speed, shape, orientation and lateral changes.

    Constant-acceleration ramps produce C1 joins. Smooth speed changes use a
    cubic velocity. Translation uses quintic rest-to-rest motion. All terms
    share the same polynomial grid and the same continuous verification.
    """

    def __init__(self, start: float, end: float, p: Array, v: Array):
        self.start, self.end = start, end
        self.p = array2(p)
        self.v = np.broadcast_to(v, self.p.shape)
        if not 0 <= start < end < np.inf or not np.isfinite(self.v).all():
            raise ValueError("invalid initial motion")
        self.changes: list[_Motion] = []
        self.joins = {float(start), float(end)}

    def _add(self, start: float, end: float, delta: ArrayLike,
             kind: str, angle: float = 0.) -> None:
        if not self.start <= start < end <= self.end:
            raise ValueError("motion outside reference domain")
        d = np.broadcast_to(np.asarray(delta, dtype=float), self.p.shape)
        if not np.isfinite(d).all() or not np.isfinite(angle):
            raise ValueError("nonfinite motion")
        self.changes.append(_Motion(start, end, d, kind, angle))
        self.joins.update((start, end))

    def translate(self, start: float, end: float, delta: ArrayLike) -> None:
        """Smooth rest-to-rest increment [2] or [N,2], including a change in F,Y."""
        self._add(start, end, delta, "position")

    def speed(self, start: float, end: float, delta: ArrayLike, *, smooth: bool = False) -> None:
        """Change velocity [2] or [N,2], continuing the resulting speed after end."""
        self._add(start, end, delta, "smooth_speed" if smooth else "speed")

    def rotate(self, start: float, end: float, slots: Array, angle: float,
               max_step_s: float = 1.0) -> None:
        """Cubic/quintic jets of physical R(theta) slots [N,2], angle in radians."""
        if max_step_s <= 0:
            raise ValueError("invalid rotation spacing")
        self._add(start, end, slots, "rotation", angle)
        self.joins.update(np.linspace(start, end, 1 + int(np.ceil((end-start)/max_step_s))))

    def lateral(self, start: float, end: float, distance: float, normal: Array,
                rate: float, acc: float, *, smooth: bool = True) -> None:
        """Prefer smoothstep. Tight gaps use an exact symmetric acceleration/coast ramp."""
        h = end - start
        if abs(distance) <= 1e-13:
            return
        if h <= 0 or min(rate, acc) <= 0:
            raise ValueError("no lateral transition time")
        if smooth and 1.875*abs(distance) <= rate*h and 10*abs(distance) <= sqrt(3)*acc*h*h:
            self.translate(start, end, distance * normal)
            return
        peak, ramp = trapezoid(distance, h, rate, acc)
        dv = np.copysign(peak, distance)*normal
        self.speed(start, start+ramp, dv)
        self.speed(end-ramp, end, -dv)

    def build(self) -> Trajectory:
        """Convert all shared joins to one ENU trajectory with one-sided accelerations."""
        times = np.array(sorted(self.joins))
        # Merge roundoff duplicates from simultaneous events, never real short phases.
        times = times[np.r_[np.diff(times) > 1e-10, True]]
        t = np.stack((times[:-1], times[1:]), axis=1)[..., None, None]
        v = np.broadcast_to(self.v, (len(times)-1, 2, *self.v.shape)).copy()
        p = self.p + (t-self.start)*self.v
        a = np.zeros_like(p)
        for event in self.changes:
            h = event.end-event.start
            z = np.clip((t-event.start)/h, 0., 1.)
            active = ((times[:-1]+times[1:])*0.5 > event.start) & (
                (times[:-1]+times[1:])*0.5 < event.end)
            d = event.change
            if event.kind == "speed":
                p += d*(0.5*h*z*z + np.maximum(t-event.end, 0.))
                v += d*z
                a[active] += d/h
            elif event.kind == "smooth_speed":
                p += d*(h*z**3*(1-.5*z) + np.maximum(t-event.end, 0.))
                v += d*z*z*(3-2*z)
                a += d*(6/h)*z*(1-z)
            else:
                s = z**3*(10+z*(-15+6*z))
                ds = (30/h)*z*z*(1-z)**2
                dds = (60/h**2)*z*(1-z)*(1-2*z)
                if event.kind == "rotation":
                    angle = event.angle
                    quarter = np.column_stack((-d[:, 1], d[:, 0]))
                    moving = np.cos(angle*s)*d + np.sin(angle*s)*quarter
                    tangent = np.stack((-moving[..., 1], moving[..., 0]), axis=-1)
                    p += moving-d
                    v += angle*ds*tangent
                    a += angle*dds*tangent - (angle*ds)**2*moving
                else:
                    p += s*d
                    v += ds*d
                    a += dds*d
        return Trajectory(times, hermite_controls(p, v, np.diff(times), a))


def trapezoid(distance: float, duration: float, max_rate: float,
              max_acc: float) -> tuple[float, float]:
    """Return peak magnitude and ramp seconds for a rest-to-rest displacement."""
    if duration <= 0 or max_rate <= 0 or max_acc <= 0:
        raise ValueError("invalid ramp limits")
    disc = duration**2 - 4*abs(distance)/max_acc
    if disc < 0:
        raise ValueError("insufficient time for bounded acceleration")
    # Stable small root of a*ramp*(duration-ramp)=distance.
    peak = 2*abs(distance)/(duration+sqrt(disc))
    if peak > max_rate:
        raise ValueError("insufficient time for bounded rate")
    return peak, peak/max_acc


@dataclass(frozen=True, slots=True)
class Limits:
    """Kinematic reference limits. Courses are constrained only above transit speed."""
    speed_mps: float = .95
    acceleration_mps2: float = .18
    course_rate_radps: float = pi/4-.43
    transit_mps: float = .30
    lateral_mps: float = .32
    lateral_acc_mps2: float = .18

    def __post_init__(self) -> None:
        values = (self.speed_mps, self.acceleration_mps2, self.course_rate_radps,
                  self.transit_mps, self.lateral_mps, self.lateral_acc_mps2)
        if min(values) <= 0 or not np.isfinite(values).all():
            raise ValueError("invalid reference limits")


@dataclass(frozen=True, slots=True)
class Domain:
    """Already-eroded thresholds. No placement errors are added by the verifier.

    bank_m [N], peer_m [N(N-1)/2], contact_m [N] excludes external radius
    and forecast error. Every polygon is a simple ENU ring [K,2].
    """
    fleet: FleetGeometry
    outer: Array
    holes: tuple[Array, ...]
    bank_m: Array
    peer_m: Array
    contact_m: Array
    tracks: tuple[Tube, ...]
    limits: Limits
    normal_en: Array
    orders: tuple[SignedOrder, ...] = ()
    axial_cap_mps: float | None = None

    def __post_init__(self) -> None:
        if (self.bank_m.shape != (self.fleet.n,) or self.contact_m.shape != self.bank_m.shape
                or self.peer_m.shape != self.fleet.i.shape or self.normal_en.shape != (2,)
                or not np.isclose(np.linalg.norm(self.normal_en), 1.0)
                or any(not np.isfinite(a).all() or np.any(a < 0)
                       for a in (self.bank_m, self.peer_m, self.contact_m))
                or any(max(o.i, o.j, o.k) >= self.fleet.n for o in self.orders)):
            raise ValueError("invalid swept domain")


@dataclass(frozen=True, slots=True)
class Verification:
    """Conservative spatial reserves, continuous derivative bounds and failure interval."""
    ok: bool
    reason: str
    interval_s: tuple[float, float]
    bank_m: float = np.inf
    peer_m: float = np.inf
    traffic_m: float = np.inf
    order_m2: float = np.inf
    speed_mps: float = 0.
    acc_mps2: float = 0.
    course_rate_radps: float = 0.
    lateral_mps: float = 0.
    lateral_acc_mps2: float = 0.
    intervals: int = 0

    @property
    def reserve_m(self) -> float:
        return min(self.bank_m, self.peer_m, self.traffic_m)


def _axis(relative: Array) -> Array:
    """Candidate separating normals [S,K,2] from synchronous [S,6,K,2] chords."""
    start = relative[:, 0]
    delta = relative[:, -1]-start
    scale = dot(delta, delta)
    lam = np.clip(-dot(start, delta)/np.maximum(scale, 1e-30), 0., 1.)
    point = start+lam[..., None]*delta
    # A chord through the origin can miss a curved detour. Subdivision will
    # resolve that case even when this initial normal is zero.
    return point/np.maximum(norm(point), 1e-15)[..., None]


def _edges(p: Array, poly: Array, margin: Array, *, inside: bool) -> Array:
    """Lower separation from every finite edge per piece, including corner support."""
    d = np.roll(poly, -1, axis=0)-poly
    if inside:
        sign = np.sign(cross(poly, d).sum())
        if np.all(sign * cross(d, np.roll(d, -1, axis=0)) >= 0):
            # The eroded convex polygon is an intersection of inset half-planes.
            normal = sign*np.column_stack((-d[:, 1], d[:, 0]))/norm(d)[:, None]
            proj = p.reshape(-1, 2) @ normal.T - dot(normal, poly)
            lower = proj.min(1).reshape(p.shape[:-1]).min(1)
            return (lower-margin).min(1)
    midpoint = p.mean(1)
    w = midpoint[:, :, None, :]-poly
    lam = np.clip(dot(w, d)/dot(d, d), 0, 1)
    axis = w-lam[..., None]*d
    axis /= np.maximum(norm(axis), 1e-15)[..., None]
    edge_max = dot(axis, poly)+np.maximum(dot(axis, d), 0.)
    low = np.einsum("sknd,sned->skne", p, axis).min(1)-edge_max
    return (low.min(2)-margin).min(1)


def _traffic(p: Array, times: Array, contact: Array, track: Tube) -> Array:
    """Time-correlated separating projection. Radius is upper-bounded by its chord."""
    if isinstance(track, DiskTube):
        relative = p-track.center(times)[:, :, None, :]
        axis = _axis(relative)
        radius = track.uncertainty(times[:, (0, -1)])
        chord = radius[:, :1] + (radius[:, 1:]-radius[:, :1])*_NODES
        gap = dot(relative, axis[:, None])-chord[..., None]
    else:
        faces = track.faces(times)
        mid = p.mean(axis=1)
        box = faces.mean(axis=1)
        axis = mid-np.clip(mid, box[:, None, 0], box[:, None, 1])
        axis /= np.maximum(norm(axis), 1e-15)[..., None]
        support = np.where(axis[:, None] >= 0, faces[:, :, None, 1], faces[:, :, None, 0])
        gap = dot(p-support, axis[:, None])
    return (gap.min(1)-contact-track.radius_m).min(1)


def _bounds(p: Array, t: Array, domain: Domain) -> Array:
    """Rows [S,10] of spatial lower bounds, kinematic upper bounds, axial slack."""
    h = (t[:, 1]-t[:, 0])[:, None, None, None]
    v = np.diff(p, axis=1)*(5/h)
    a = np.diff(v, axis=1)*(4/h)
    limits = domain.limits
    bank = _edges(p, domain.outer, domain.bank_m, inside=True)
    for poly in domain.holes:
        bank = np.minimum(bank, _edges(p, poly, domain.bank_m, inside=False))
    fleet = domain.fleet
    rel = p[:, :, fleet.i]-p[:, :, fleet.j]
    peer = (dot(rel, _axis(rel)[:, None]).min(1)-domain.peer_m).min(1)
    traffic = np.full(len(p), np.inf)
    if domain.tracks:
        times = t[:, :1]+_NODES*(t[:, 1:]-t[:, :1])
        for track in domain.tracks:
            traffic = np.minimum(traffic, _traffic(p, times, domain.contact_m, track))
    order = np.full(len(p), np.inf)
    for o in domain.orders:
        edge1 = p[:, :, o.j]-p[:, :, o.i]
        edge2 = p[:, :, o.k]-p[:, :, o.i]
        signed = o.sign*cross(edge1[:, :, None], edge2[:, None])
        order = np.minimum(order, signed.min((1, 2))-o.minimum_m2)
    speed = norm(v).max(1)
    acc = norm(a).max((1, 2))
    # Convex control hulls enclose all simultaneous products. On a piece
    # straddling the course threshold, restrict the denominator to the
    # positive-speed subset. No division by speed is used in the rest regime.
    den = dot(v[:, :, None], v[:, None]).min((1, 2))
    num = np.abs(cross(v[:, :, None], a[:, None])).max((1, 2))
    omega = np.where(speed >= limits.transit_mps, num/np.maximum(den, limits.transit_mps**2), 0.)
    vb = np.abs(dot(v.mean(2), domain.normal_en)).max(1)
    ab = np.abs(dot(a.mean(2), domain.normal_en)).max(1)
    axial = np.full(len(p), np.inf)
    if domain.axial_cap_mps is not None:
        vs = cross(v, domain.normal_en)
        axial = np.minimum(vs.min((1, 2)), domain.axial_cap_mps-vs.max((1, 2)))
    return np.column_stack((bank, peer, traffic, order, speed.max(1), acc, omega.max(1),
                            vb, ab, axial))


def _violates_at_midpoint(p: Array, t: Array, domain: Domain,
                           slack: Array) -> tuple[int, int] | None:
    """Cheap strict counterexamples on ambiguous pieces, never positive evidence."""
    suspect = np.flatnonzero((slack < 0.).any(1))
    h = (t[suspect, 1]-t[suspect, 0])[:, None, None]
    controls = p[suspect]
    xy = np.einsum("i,sind->snd", _MID[5], controls)
    v = np.einsum("i,sind->snd", _MID[4], np.diff(controls, axis=1))*(5/h)
    a = np.einsum("i,sind->snd", _MID[3], np.diff(controls, n=2, axis=1))*(20/h**2)
    speed = norm(v)
    limits = domain.limits
    bad = np.zeros((len(xy), 10), dtype=bool)
    bad[:, 4] = speed.max(1) > limits.speed_mps+1e-10
    bad[:, 5] = norm(a).max(1) > limits.acceleration_mps2+1e-10
    bad[:, 6] = ((speed >= limits.transit_mps)
                 & (abs(cross(v, a)) > limits.course_rate_radps*speed**2+1e-10)).any(1)
    bad[:, 7] = abs(dot(v.mean(1), domain.normal_en)) > limits.lateral_mps+1e-10
    bad[:, 8] = abs(dot(a.mean(1), domain.normal_en)) > limits.lateral_acc_mps2+1e-10
    if np.any(slack[:, 0] < 0):
        bad[:, 0] = (~contains(domain.outer, xy)).any(1)
        for wall in (domain.outer, *domain.holes):
            bad[:, 0] |= (edge_distances(wall, xy).min(-1) < domain.bank_m).any(1)
        for hole in domain.holes:
            bad[:, 0] |= contains(hole, xy).any(1)
    if np.any(slack[:, 1] < 0):
        bad[:, 1] = (domain.fleet.distances(xy) < domain.peer_m).any(1)
    if np.any(slack[:, 2] < 0):
        times = t[suspect].mean(1)
        for track in domain.tracks:
            if isinstance(track, DiskTube):
                distance = norm(xy-track.center(times)[:, None])-track.uncertainty(times)[:, None]
            else:
                boxes = track.faces(times)
                distance = norm(xy-np.clip(xy, boxes[:, None, 0], boxes[:, None, 1]))
            bad[:, 2] |= (distance < domain.contact_m+track.radius_m).any(1)
    if not bad.any():
        return None
    r, c = np.argwhere(bad)[0]
    return int(suspect[r]), int(c)


def verify(path: Trajectory, domain: Domain, *, max_depth: int = 9,
           budget: CheckBudget | None = None) -> Verification:
    """Continuous inner test with adaptive de Casteljau subdivision.

    Unknown intervals fail admission. Subdivision never marks the parent
    schedule family infeasible. A bound on one component can reject the trial.
    """
    if path.controls.shape[2] != domain.fleet.n or max_depth < 0:
        raise ValueError("wrong fleet or negative subdivision depth")
    x0 = path.controls[0, 0]
    if (not contains(domain.outer, x0, boundary=False).all()
            or any(contains(hole, x0).any() for hole in domain.holes)):
        return Verification(False, "initial inclusion", (path.start_s, path.start_s))
    p = path.controls
    t = np.stack((path.times[:-1], path.times[1:]), axis=1)
    limits = domain.limits
    thresholds = np.array([limits.speed_mps, limits.acceleration_mps2, limits.course_rate_radps,
                           limits.lateral_mps, limits.lateral_acc_mps2])
    names = ("bank", "peer", "traffic", "signed order", "speed", "acceleration",
             "course rate", "lateral rate", "lateral acceleration", "axial rate")
    spatial, motion = np.full(4, np.inf), np.zeros(5)
    intervals = 0
    for depth in range(max_depth + 1):
        if budget is not None:
            budget()
        b = _bounds(p, t, domain)
        slack = np.column_stack((b[:, :4], thresholds-b[:, 4:9], b[:, 9]))
        if np.isnan(slack).any():
            raise ValueError("indeterminate sweep")
        ok = (slack >= 0.).all(1)
        if ok.any():
            spatial = np.minimum(spatial, b[ok, :4].min(0))
            motion = np.maximum(motion, b[ok, 4:9].max(0))
            intervals += int(ok.sum())
        if ok.all():
            return Verification(True, "", (path.start_s, path.expiry_s),
                                *map(float, spatial), *map(float, motion), intervals)
        failed = np.flatnonzero(~ok)
        worst = int(failed[np.argmin(slack[failed].min(1))])
        which = int(slack[worst].argmin())
        counter = _violates_at_midpoint(p, t, domain, slack) if depth <= 3 else None
        if counter:
            worst, which = counter
        if counter or depth == max_depth or len(failed) > 1024:
            return Verification(False, names[which], tuple(map(float, t[worst])),
                                *map(float, b[worst, :9]), intervals)
        # Only bisect ambiguous pieces. The six control points (not just
        # endpoints) are transformed exactly in real arithmetic.
        pf = p[failed]
        p = (_HALF @ pf[:, None].reshape(len(pf), 1, 6, -1)).reshape(-1, 6, domain.fleet.n, 2)
        left, right = t[failed].T
        mid = (left+right)*.5
        t = np.column_stack((left, mid, mid, right)).reshape(-1, 2)
    raise RuntimeError("unreachable refinement state")


@dataclass(frozen=True, slots=True)
class Refuge:
    """A candidate stop centre in local coordinates. Verify the approach separately."""
    station_m: float
    lateral_m: float
    arrival_s: float
    expiry_s: float
    side: int
    signed_reserve_m: float


def refuge_sites(station: float, slots: Array, bank_band: tuple[float, float],
                  contact_m: Array, tracks: Sequence[Tube], arrival: float, expiry: float,
                  required_until: float, *, bank_refuge: bool = True) -> tuple[Refuge, ...]:
    """Balance signed traffic support against bank room for a finite stationary hold.

    All inputs are in the same local chart. For a westbound, expanding box
    the supporting tangent at each eastern-face arrival is T5's tighter
    condition. Other directions use a conservative interval support. Unproved
    signs are never evidence of physical exclusion. Every returned candidate
    still needs a full continuous approach and occupation check.
    """
    if not arrival < expiry or expiry < required_until:
        return ()
    lower, upper = map(float, bank_band)
    if lower > upper:
        return ()
    x, y = station+slots[:, 0], slots[:, 1]
    sites = []
    for sign in (-1, 1):
        bank = upper if sign > 0 else -lower
        need = max(0., lower if sign > 0 else -upper)
        for track in tracks:
            distance = track.radius_m+contact_m
            if isinstance(track, RectangleTube):
                faces = track.faces(np.array([arrival, expiry]))
                active = ((faces[:, 0, 0].min() < x+distance)
                          & (faces[:, 1, 0].max() > x-distance))
                side = int(sign > 0)
                extreme = max(sign*faces[:, side, 1])
                demand = extreme-sign*y+distance
                slope = sign*track.slope[side, 1]
                u = -track.slope[1, 0]
                if slope >= 0 and u > 0:
                    ti = (track.intercept[1, 0]-x)/u
                    tangent = (sign*track.intercept[side, 1]+slope*ti-sign*y
                               + distance*hypot(1., slope/u))
                    demand = np.where(ti >= arrival, np.minimum(demand, tangent), demand)
            else:
                centers = track.center(np.array([arrival, expiry]))
                distance = distance+track.uncertainty(expiry)
                active = ((centers[:, 0].min() < x+distance) & (centers[:, 0].max() > x-distance))
                demand = max(sign*centers[:, 1])-sign*y+distance
                vx, vy = track.velocity
                if abs(vx) > 1e-12:
                    at_x = centers[0, 1] + (x-centers[0, 0])*vy/vx
                    tangent = sign*(at_x-y)+distance*hypot(1., vy/vx)
                    demand = np.minimum(demand, tangent)
            if active.any():
                need = max(need, float(demand[active].max()))
        if need <= bank:
            value = 0. if need == 0 else (need+bank)/2
            if bank_refuge and value:
                sites.append(Refuge(station, sign*value, arrival, expiry, sign,
                                    min(bank-value, value-need)))
    # Centerline is only a trial, even for the negative control. It must pass verify().
    if lower <= 0 <= upper:
        sites.append(Refuge(station, 0., arrival, expiry, 0, min(-lower, upper)))
    return tuple(sorted(sites, key=lambda s: (-abs(s.side), -s.signed_reserve_m, s.side)))


def terminal_dwell(path: Trajectory, arrival: float, slots: Array, center: Array,
                   dwell_s: float, *, position_tolerance: float = 1e-7,
                   speed_tolerance: float = 1e-7) -> bool:
    """Require simultaneous labelled position and velocity over the entire final dwell."""
    if (arrival < path.start_s or arrival >= path.expiry_s
            or path.expiry_s-arrival < dwell_s-1e-10):
        return False
    remainder = path.restrict(arrival)
    controls = remainder.controls
    v = np.diff(controls, axis=1)*5/np.diff(remainder.times)[:, None, None, None]
    return bool(norm(controls-(center+slots)).max() <= position_tolerance
                and norm(v).max() <= speed_tolerance)


def gate_occupancy(path: Trajectory, begin: float, end: float, origin: Array, axes: Array,
                   axial: tuple[float, float], side: int, lateral: float) -> bool:
    """All labelled centres must be in the closed gated rectangle for the entire window."""
    if side not in (-1, 1) or not path.start_s <= begin < end <= path.expiry_s:
        return False
    rows = (path.restrict(begin, end).controls-origin) @ axes
    return bool(rows[..., 0].min() >= axial[0] and rows[..., 0].max() <= axial[1]
                and (side*rows[..., 1]).min() >= lateral)


def passage_times(path: Trajectory, origin: Array, tangent: Array,
                  entrance: float, exit_: float) -> tuple[float, float]:
    """First entry and final exit for ordered planes in a monotone crossing.

    Only pieces actually touching a plane require nonnegative derivative controls.
    A later reverse crossing is rejected. Both planes must be eroded as specified.
    """
    if not entrance < exit_:
        raise ValueError("unordered portal planes")
    axial = dot(path.controls-origin, tangent)

    def hits(station: float) -> Array:
        if np.any(axial[0, 0] > station) or np.any(axial[-1, -1] < station):
            raise ValueError("missing entrance or exit")
        possible = (axial.min(1) <= station) & (axial.max(1) >= station)
        moving = np.diff(axial, axis=1)
        if np.any((moving.min(1) < -1e-12) & possible):
            raise ValueError("uncertain or reversing portal occupancy")
        indices = np.argmax(axial[:, -1] >= station, axis=0)
        p = axial[indices, :, np.arange(axial.shape[2])]
        lo, hi = np.zeros(len(indices)), np.ones(len(indices))
        for _ in range(48):
            mid = (lo+hi)/2
            before = np.sum(_bernstein(5, mid)*p, axis=1) < station
            lo, hi = np.where(before, mid, lo), np.where(before, hi, mid)
        return path.times[indices]+np.diff(path.times)[indices]*hi

    return float(hits(entrance).min()), float(hits(exit_).max())
