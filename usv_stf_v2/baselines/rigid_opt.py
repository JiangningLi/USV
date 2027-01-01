"""B1. Pose and timing search with one common rigid transformation.

Each trial has an independent speed and orientation. A multiresolution grid
refines the lateral search. Only the common pose is actuated by
the reference generator, with ordinary measured tracking errors per hull.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np

from .common import Array, DT, Fix, Planner, bound, ease, follow, norm, wrap


def rotate(slots: Array, theta: Array | float) -> Array:
    """Rotate [N,2] rows by angles [...] into [...,N,2]."""
    c, s = np.cos(theta), np.sin(theta)
    mat = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), -2)
    return slots @ mat


def minimum_width(slots: Array) -> float:
    """Rigid minimum support width over all angles, including edge normals."""
    a, b = np.triu_indices(len(slots), 1)
    if not len(a):
        return 0.
    d = slots[a] - slots[b]
    normal = np.column_stack((-d[:, 1], d[:, 0])) / norm(d)[:, None]
    return float(np.ptp(slots @ normal.T, axis=0).min())


@dataclass(frozen=True, slots=True)
class Transfer:
    """Rigid lane change between successive abeam windows, all labels retained."""
    first: int
    second: int
    angle: float
    speed: float
    initial_y: float
    final_y: float
    shift_s: float
    duration_s: float

    def sample(self, f: Fix, speed: float, preview: float) -> tuple[float, float]:
        """Recompute passage timing from the latest measured contact velocities."""
        contacts = f.obstacles[[self.first, self.second]]
        arrival = (contacts[:, 0]-f.center[0])/np.maximum(.1, speed-contacts[:, 2])
        d = self.final_y-self.initial_y
        z = float(np.clip(.5+(preview-arrival.mean()-self.shift_s)/self.duration_s, 0., 1.))
        return self.initial_y + d*float(ease(z)), d*6*z*(1-z)/self.duration_s


class B1_RigidOpt(Planner):
    """Receding constant-pose passage search, then bounded rigid pose tracking."""
    name = "B1_RigidOpt"

    def _reset(self) -> None:
        self.theta = self.bias = self.omega = self.lateral = 0.
        self.goal = (0., 0., self.pace)
        self.width = minimum_width(self.slots)
        self.radius = float(norm(self.slots).max())
        self.diameter = float(norm(self.slots[:, None] - self.slots).max())
        self.grid = np.deg2rad(np.arange(-180., 180., 10.))
        self.speeds = np.array([self.pace, .70*self.pace, .43*self.pace,
                                min(1.36*self.pace, .91*self.cap)])
        self.refresh = 0
        self.transfer: Transfer | None = None
        self.contact_keys: frozenset[str] = frozenset()
        self.staging: float | None = None

    def _two_windows(self, f: Fix) -> Transfer | None:
        """Optimize a translated rigid pose across a conflicting traffic pair.

        Search both orientation and speed, with a cubic lateral transfer about
        the midpoint of the predicted arrivals. Evaluate each label at and
        around its own abeam time, including the sweep across both banks.
        """
        obs = f.obstacles
        ids = np.flatnonzero((obs[:, 2] < -.02) & (obs[:, 0] > f.center[0]))
        if len(ids) < 2:
            return None
        eta = (obs[ids, 0]-f.center[0])/(self.pace-obs[ids, 2])
        i, j = map(int, ids[np.argsort(eta)[:2]])
        if eta.min() > self.cfg["preview"] + 4. or obs[i, 1]*obs[j, 1] >= 0.:
            return None
        angles, speed, shift = [v.ravel() for v in np.meshgrid(
            np.deg2rad(np.arange(-90., 91., 5.)), self.speeds[:3], np.linspace(-1.5, 1.5, 7))]
        ref = rotate(self.slots, angles)
        x, y = ref[..., 0], ref[..., 1]
        high, low = y.max(axis=1), y.min(axis=1)
        start, finish = [], []
        for k in (i, j):
            safety = obs[k, 4]+float(max(f.radius))+self.margin+self.cfg["buffer"]
            goal = obs[k, 1]-high-safety if obs[k, 1] > 0. else obs[k, 1]-low+safety
            start.append(goal)
            finish.append((obs[k, 0]-f.center[0])/(speed-obs[k, 2]))
        y1, y2 = start
        middle = .5*(finish[0]+finish[1])+shift
        duration = np.maximum(3.5, 1.5*abs(y2-y1)/.54)
        water = self.chart.half_width-float(max(f.radius))-.20
        excess = np.maximum(np.maximum(y1, y2)+high, -np.minimum(y1, y2)-low)-water
        risk = 1000.*np.maximum(0., excess)**2
        for k in (i, j):
            closing = speed-obs[k, 2]
            dx = np.linspace(-1.55, 1.55, 13)
            times = (obs[k, 0]-f.center[0]-x[:, :, None]+dx)/closing[:, None, None]
            fraction = ease(.5+(times-middle[:, None, None])/duration[:, None, None])
            bias = y1[:, None, None]+(y2-y1)[:, None, None]*fraction
            dy = bias+y[:, :, None]-obs[k, 1]-obs[k, 3]*times
            d = np.hypot(dx, dy).min(axis=(1, 2))
            demand = obs[k, 4]+float(max(f.radius))+self.margin+self.cfg["buffer"]
            risk += 600.*np.maximum(0., demand-d)**2
        score = (risk+.35*angles**2+.18*shift**2+.05*(y1**2+y2**2)
                 +2.*(speed/self.pace-1.)**2)
        best = int(score.argmin())
        self.diagnostics.update(transfer_cost=float(score[best]), candidates=len(score))
        return Transfer(i, j, *(float(a[best]) for a in (angles, speed, y1, y2, shift, duration)))

    def _objective(self, f: Fix, theta: Array, y: Array, speed: Array) -> Array:
        """Exact constant-velocity CPA for [K] steady rigid poses over preview.

        Also penalize pose changes too large for the remaining approach time.
        The contraction of the available survey interval in a taper is included
        whenever the rigid footprint will reach it within the horizon.
        """
        horizon = self.cfg["preview"]
        shape = rotate(self.slots, theta)
        x = f.center[0] + shape[:, :, 0]
        lateral = y[:, None] + shape[:, :, 1]
        pad = float(f.radius.max()) + .23
        lo, hi = self.chart.bounds(x, pad)
        if self.chart.gate and self.staging is None:
            a, b = self.chart.gate
            reaches = (x + horizon * max(self.speeds) >= a-1.8) & (x <= b+1.2)
            lo = np.where(reaches, np.maximum(lo, -self.chart.half_width + pad), lo)
            hi = np.where(reaches, np.minimum(hi, self.chart.half_width - pad), hi)
        shore = np.maximum(lo-lateral, lateral-hi).max(axis=1)
        angle = np.abs(wrap(theta-self.theta))
        shift = abs(y-self.bias)
        turn_time = np.maximum(angle / self.cfg["turn"], shift / .45)
        penalty = 900.*np.maximum(0., shore)**2
        for ox, oy, vx, vy, radius in f.obstacles:
            if (ox < f.p[:, 0].min() - radius - 1. or
                    ox > f.p[:, 0].max() + (max(self.speeds) - vx)*horizon + 2.):
                continue
            dx, dy = ox-x, oy-lateral
            rel = speed[:, None] - vx
            t = (rel*dx - vy*dy) / (rel*rel + vy*vy + 1e-9)
            # Select threats by the common spatial horizon above. Evaluate
            # their whole encounter, so slowing cannot hide an obstacle just
            # beyond the last prediction node.
            t = np.maximum(t, 0.)
            d = np.hypot(dx-rel*t, dy+vy*t)
            required = radius+f.radius[None, :]+self.margin+self.cfg["buffer"]
            violation = np.maximum(0., required-d)
            # Physical penetration is more costly than losing the extra buffer.
            penalty += 175.*np.max(violation, axis=1)**2
            penalty += 1650.*np.maximum(0., np.max(violation-self.margin+.18, axis=1))**2
            relevant = np.any((d < required+shift[:, None]+self.radius*angle[:, None])
                              & (dx > -.6), axis=1)
            available = np.min(np.where(dx > -.6, t, np.inf), axis=1)
            penalty += .045*relevant*np.maximum(0., turn_time-available)**2
        # Smoothness and trim, in addition to the clearance objective. Small
        # hysteresis preserves the chosen encounter side under symmetric data.
        old_theta, old_y, old_speed = self.goal
        return (penalty + .10*y*y + .24*wrap(theta)**2 + .028*shift**2
                + .04*angle**2 + .25*(y-old_y)**2 + .47*wrap(theta-old_theta)**2
                + 1.4*((speed-self.pace)/self.pace)**2 + .52*(speed-old_speed)**2)

    def _optimize(self, f: Fix) -> tuple[float, float, float]:
        """Global coarse grid plus two bounded local refinements in all axes."""
        span = float(max(abs(self.chart.lower).max(), abs(self.chart.upper).max()))
        yaw = np.r_[self.grid, self.goal[0]]
        lateral = np.r_[np.arange(-math.floor(span*4), math.floor(span*4)+1)*.25, self.goal[1]]
        args = np.meshgrid(yaw, lateral, self.speeds, indexing="ij")
        theta, y, speed = [a.ravel() for a in args]
        count = len(y)
        for da, dy, dv in ((4., .10, .055), (1., .025, .015)):
            idx = int(self._objective(f, theta, y, speed).argmin())
            theta, y, speed = [a.ravel() for a in np.meshgrid(
                theta[idx]+np.deg2rad(da)*np.arange(-2, 3),
                y[idx]+dy*np.arange(-2, 3),
                np.clip(speed[idx]+dv*np.arange(-2, 3), .27, .92*self.cap))]
            count += len(y)
        score = self._objective(f, theta, y, speed)
        i = int(score.argmin())
        self.diagnostics.update(candidates=count, objective=float(score[i]))
        return float(wrap(theta[i])), float(y[i]), float(speed[i])

    def _plan(self, f: Fix) -> Array:
        if self.contact_keys != self.tracks:
            self.transfer = None
            self.contact_keys = frozenset(self.tracks)
            self.refresh = f.index
        span = self.cfg["preview"] * max(self.speeds)
        active = bool(len(f.obstacles) and np.any(
            (f.obstacles[:, 0] > f.center[0] - self.radius - 2.) &
            (f.obstacles[:, 0] - f.center[0] < span + self.radius + 2.
             - self.cfg["preview"]*f.obstacles[:, 2])))
        blocked = False
        if self.chart.gate:
            a, b = self.chart.gate
            gap = a - float(f.p[:, 0].max())
            active |= bool(gap < span and f.p[:, 0].min() < b + 2.)
            # A shorter constriction can be threaded obliquely. Only claim a
            # rigid space obstruction if the entire diameter fits in the reach.
            blocked = (2*self.chart.half_width < self.width + 2*float(f.radius.min())
                       and b-a >= self.diameter and gap < 3.)
            # A passing encounter may fit in the approach but not beside the
            # throat. Slow the *same rigid pose* upstream until traffic clears.
            if len(f.obstacles):
                moving = f.obstacles[(f.obstacles[:, 2] < -.02)
                                     & (f.obstacles[:, 0] > f.p[:, 0].min()-1.8)]
                if not len(moving):
                    self.staging = None
                elif self.staging is None:
                    ox, oy, vx, _, r = moving[0]
                    eta = (ox-f.center[0])/(self.pace-vx)
                    need = self.width+2*float(max(f.radius))+self.margin+r+.16-abs(oy)
                    if (self.chart.half_width < need < self.chart.upper[0] and
                            0. < eta < 2.*self.cfg["preview"] and f.center[0] < a-self.radius-3.):
                        self.staging = a-self.radius-3.
                        self.refresh = f.index
                active |= self.staging is not None
        if self.transfer and f.obstacles[self.transfer.second, 0] < f.p[:, 0].min()-1.65:
            self.transfer = None
            self.refresh = f.index
        if self.transfer is None:
            self.transfer = self._two_windows(f)
        lane_rate = 0.
        if self.transfer:
            tr = self.transfer
            v = max(.2, .75*tr.speed+.25*float(f.v[:, 0].mean()))
            y, lane_rate = tr.sample(f, v, .38)
            self.goal = (tr.angle, y, tr.speed)
        elif not active:
            self.goal = (0., 0., self.pace)
            self.refresh = f.index
        elif f.index >= self.refresh:
            self.goal = self._optimize(f)
            self.refresh = f.index + 5
        theta, y, speed = self.goal
        if self.staging is not None:
            speed = min(speed, max(0., .45*(self.staging-f.center[0])), .68*self.pace)
        diff = float(wrap(theta-self.theta))
        turn = min(self.cfg["turn"], .25/max(.1, self.radius))
        self.omega = follow(self.omega, float(np.clip(.63*diff, -turn, turn)), .095)
        offset = rotate(self.slots, self.theta)
        # A rotation that ends at an admissible pose may sweep a wider beam
        # en route. Limit the centre using both present and near-future beams.
        shapes = rotate(self.slots, self.theta + np.array([0., 1., 2.])*self.omega)
        x = f.center[0]+shapes[:, :, 0]+np.array([0., 1., 2.])[:, None]*speed
        reserve = .12 + .42*abs(self.lateral) + .25*abs(self.omega)*self.radius
        lo, hi = self.chart.bounds(x, float(f.radius.max())+reserve)
        lower = float(np.max(lo-shapes[:, :, 1]))
        upper = float(np.min(hi-shapes[:, :, 1]))
        if lower <= upper:
            y = max(lower, min(upper, y))
        desired = .57*(y-self.bias) + lane_rate
        if self.transfer:
            self.lateral = follow(self.lateral, float(np.clip(desired, -.57, .57)), .40)
        else:
            self.lateral = follow(self.lateral, float(np.clip(desired, -.40, .40)), .17)
        tangent = np.column_stack((-offset[:, 1], offset[:, 0]))
        vref = self.omega*tangent + (speed, self.lateral)
        err = offset + (f.center[0], self.bias) - f.p
        wish = vref + .54*err + .42*(vref-f.v)
        # Project the common transverse velocity, without moving individual
        # slots, when measured sway would carry a disk into a bank.
        lo, hi = self.chart.bounds(f.p[:, 0]+f.v[:, 0], float(max(f.radius))+.10)
        drift = f.p[:, 1]+.65*f.v[:, 1]+.70*wish[:, 1]
        a, b = float((lo-drift).max()), float((hi-drift).min())
        if a <= b:
            wish[:, 1] += max(a, min(0., b))/.70
        self.theta = float(wrap(self.theta + DT*self.omega))
        self.bias += DT*self.lateral
        self.diagnostics.update(theta=self.theta, lateral=self.bias, timing=speed, blocked=blocked,
                                transfer=self.transfer is not None, staging=self.staging)
        if blocked:
            return np.zeros_like(wish)
        return bound(wish, .90*self.cap)

