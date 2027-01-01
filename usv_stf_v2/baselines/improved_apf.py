"""B2. Cooperative velocity-sensitive field with two-circle escape targets.

This is a method-family implementation. The circle geometry, hysteresis and
gains are local choices. B5 uses the same field to generate a moving preview.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .common import (Array, DT, Fix, Planner, approach_times, bound, ease, follow,
                     motion_preview, norm, order_column, staged, unit)


def sigmoid(x: Array) -> Array:
    """Numerically stable logistic transition, preserving the shape of x."""
    return 1./(1.+np.exp(-np.clip(x, -50., 50.)))


def escape_points(center: Array, radius: Array, side: float, extra: float = .66) -> Array:
    """Upstream intersection of the inner tangent with the outer circle [M,2].

    The inner exclusion radius is R. The outer capture radius is R+extra.
    On a head-on approach y=side*R is tangent to the inner circle.
    """
    lead = np.sqrt(extra * (2*radius + extra))
    return center + np.stack((-lead, side*radius), axis=-1)


def peer_force(f: Fix, separation: float, gain: float) -> Array:
    """Antisymmetric pair potentials [N,2] with relative closing damping."""
    delta = f.p[:, None] - f.p
    distance = norm(delta)
    direction = unit(delta)
    closing = np.maximum(0., -np.sum((f.v[:, None]-f.v) * direction, axis=-1))
    weight = sigmoid((separation+.155-distance+.55*closing)/.065)
    return gain*np.sum((.21+.43*closing)[..., None]*weight[..., None]*direction, axis=1)


@dataclass(frozen=True, slots=True)
class Field:
    """[N,2] moving slots, tangent velocity, field and direct cooperative output."""
    target: Array
    feed: Array
    repulsion: Array
    velocity: Array


class B2_ImprovedAPF(Planner):
    """Continuous field guidance with adaptive labelled slots and escape memory."""
    name = "B2_ImprovedAPF"

    def _reset(self) -> None:
        self.side = 0.
        self.narrow = self.offset = self.offset_rate = 0.
        self.column = order_column(self.slots, self._spacing(max(self.peer+.41, 1.42)))
        self.traps = 0
        self.stalled = 0
        self.attraction = .68

    def _targets(self, f: Fix) -> tuple[float, float, float]:
        """Width demand, signed tangent offset and pace for the collective field."""
        q, shift, speed = 0., 0., self.pace
        max_half = float(np.max(abs(self.slots[:, 1])))
        h = self.cfg["preview"]
        pad = float(max(f.radius)) + .25
        if self.chart.gate:
            a, b = self.chart.gate
            front = max(self.column[:, 0].max(), self.slots[:, 0].max())
            dx = a - f.center[0] - front
            if dx < (h+3.)*self.pace and min(f.p[:, 0]) < b+1.7:
                q = float(ease((h+3.-dx/self.pace)/max(h-1., 1.))) * float(
                    self.chart.half_width < pad+max_half+.25)
                if self.chart.half_width < pad+.5 and dx < 5.:
                    speed = max(speed, .95*self.cap)
        if not len(f.obstacles):
            return q, shift, speed
        t = approach_times(f, self.pace)
        closing = np.maximum(.15, self.pace-f.obstacles[:, 2])
        lead = max(self.column[:, 0].max(), self.slots[:, 0].max())
        contact_time = t - lead / closing
        lead_out = f.obstacles[:, 0] - f.p[:, 0].min()
        ahead = (lead_out > -f.obstacles[:, 4]-1.30) & np.isfinite(t)
        activation = ease((h+4.5-contact_time)/h)*ahead
        if not np.any(activation):
            self.side = 0.
            return q, shift, speed
        y = f.obstacles[:, 1] + f.obstacles[:, 3]*np.clip(t, 0., 50.)
        allowance = np.minimum(.9, abs(f.obstacles[:, 3]) * (lead+1.2) / closing)
        radius = f.obstacles[:, 4]+float(max(f.radius))+self.margin+.33+allowance
        half = self.chart.half_width - pad
        # Score the port and starboard escape circles cooperatively. A further
        # visible contact can veto an otherwise attractive dead-end side.
        if not self.side:
            sides = np.array([1., -1.])
            s = sides[:, None]
            demand = np.maximum(0., radius + s*y)*ahead
            cost = np.max(demand, axis=1) + .12*np.sum(demand*activation, axis=1)
            cost += 9.*np.maximum(0., np.max(demand, axis=1)-half)
            cost += .55*np.sum(s*f.obstacles[:, 3]*activation, axis=1)
            self.side = float(sides[np.argmin(cost)])
        center = np.stack((f.obstacles[:, 0], y), axis=-1)
        tangents = escape_points(center, radius, self.side)
        push = np.maximum(0., self.side*tangents[:, 1])
        effective = float(np.max(push*activation))
        room = half - float(np.max(push*ahead))
        # Very little spare room calls for a full column. Otherwise retain the
        # cross-track extent of the nominal slots, including in open encounters.
        need = float(np.clip((2*max_half+.45-room)/max(.35, 1.45*max_half), 0., 1.))
        q = max(q, need*float(activation.max()))
        extent = max_half * (1.-q**1.65)
        shift = self.side*min(max(0., half-extent),
                              effective+extent*float(activation.max()))
        return q, shift, speed

    def _repel(self, f: Fix, target: Array) -> Array:
        """Sigmoid CPA field, bounded bank pressure, peer and trap terms [N,2]."""
        force = peer_force(f, self.peer, self.cfg.get("peer_gain", .9))
        lo, hi = self.chart.bounds(f.p[:, 0]+.58*f.v[:, 0], float(f.radius.max())+.09)
        # Two opposing bank fields overlap in a narrow gate. Normalize their
        # combined local stiffness by the fraction of free beam remaining.
        scale = np.clip((hi-lo)/1.1, 0., 1.)**2
        force[:, 1] += .26*scale*(sigmoid((lo+.16-f.p[:, 1])/.074)
                            - sigmoid((f.p[:, 1]-hi+.16)/.074))
        if not len(f.obstacles):
            return force
        time, miss = motion_preview(f, self.pace, self.cfg["preview"])
        separation = f.obstacles[None, :, 4] + f.radius[:, None] + self.margin
        delta = f.p[:, None] - f.obstacles[None, :, :2]
        distance = norm(delta)
        closing = -np.sum(unit(delta)*(f.v[:, None]-f.obstacles[None, :, 2:4]), axis=2)
        active = sigmoid((separation+.29-norm(miss))/.117) * sigmoid((4.-time)/.69)
        active *= sigmoid((time+.48)/.15)
        strength = sigmoid((separation+.24-distance)/.13)*(1.+np.maximum(0., closing))
        force += self.cfg["gain"]*.32*np.sum(unit(delta)*strength[:, :, None], axis=1)
        # Cancellation, blocked line of sight, or a target inside the inner
        # disk activates the outer-circle target. A selected side stays fixed
        # until the whole formation has travelled past the contact.
        blocked = (norm(target[:, None]-f.obstacles[None, :, :2]) < separation)
        trapped = (abs(miss[:, :, 1]) < .23) & (time >= 0.) & (time < 5.)
        if self.stalled >= 4:
            trapped |= (time >= 0.) & (time < 6.)
        self.traps += int(np.any(trapped | blocked))
        outer = escape_points(f.obstacles[:, :2], separation.max(0)+.20, self.side or 1.)
        escape = unit(outer[None, :, :] - f.p[:, None, :])
        sign = np.where(abs(miss[:, :, 1]) < .12, self.side or 1., -np.sign(miss[:, :, 1]))
        drift = np.where(trapped | blocked, .36*escape[:, :, 1], .19*sign)
        force[:, 1] += self.cfg["gain"]*np.sum(active*drift, axis=1)
        return force

    def _field(self, f: Fix) -> Field:
        """One causal feedback update. Subsequent preview construction is pure."""
        desired, shift, speed = self._targets(f)
        was = staged(self.slots, self.column, self.narrow)
        self.narrow = follow(self.narrow, desired, .105)
        self.offset_rate = follow(self.offset_rate, float(np.clip(.53*(shift-self.offset),
                                                                  -.415, .415)), .18)
        shape = staged(self.slots, self.column, self.narrow)
        target = was + (f.center[0], self.offset)
        self.offset += DT*self.offset_rate
        feed = (shape-was)/DT + (speed, self.offset_rate)
        self.stalled = self.stalled+1 if f.v[:, 0].mean() < .16 else 0
        repel = self._repel(f, target)
        v = feed + self.attraction*(target-f.p) + .32*(feed-f.v) + repel
        v[:, 0] = np.maximum(.22, v[:, 0])
        v = bound(v, (.967 if speed > .94*self.cap else .89)*self.cap)
        self.diagnostics.update(escape_count=self.traps, side=self.side,
                                offset=self.offset, compression=self.narrow,
                                max_force=float(norm(repel).max()))
        return Field(target, feed, repel, v)

    def _plan(self, f: Fix) -> Array:
        return self._field(f).velocity

