"""Shared v1 dispatch, speed service, supervisor and software waypoint receiver.

50 Hz local navigation has [N,6] columns east, north, yaw, ground east/north
velocity, yaw rate. The tracker cannot access private hydrodynamics or traffic.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .geometry import ConnectedFence
from .types import DECISION_NS, FormationCommand, Mission, SensorObservation
from .wire import validate_command, validate_observation

Array = NDArray[np.float64]


def project_velocity(wish: Array, reference: Array, cap: float) -> Array:
    """Project [N,2] onto the forward service set, including the idle option."""
    norm = np.linalg.norm(reference, axis=1)
    d = reference / np.maximum(norm[:, None], 1e-12)
    p = wish - np.minimum(np.sum(wish * d, axis=1), 0.)[:, None] * d
    size = np.linalg.norm(p, axis=1)
    move = (norm > 1e-12) & (size > .10) & (cap >= .20)
    return p * (move * np.clip(size, .20, cap) / np.maximum(size, 1e-12))[:, None]


def dispatch(xy: Array, velocity: Array, cap: float, fence: ConnectedFence) -> Array:
    """Apply the exact clipped shared velocity-to-waypoint rule. Output [N,3]."""
    if (xy.shape != velocity.shape or xy.ndim != 2 or xy.shape[1] != 2
            or not np.isfinite(xy).all() or not np.isfinite(velocity).all()):
        raise ValueError("malformed dispatch")
    out = np.empty((len(xy), 3))
    for i, (p, v) in enumerate(zip(xy, velocity)):
        x, y = float(p[0]), float(p[1])
        vx, vy = float(v[0]), float(v[1])
        mag = math.hypot(vx, vy)
        speed = min(cap, mag)
        length = min(1.05, max(.75, .55 * speed)) if speed > .05 else .55 * speed
        if speed <= .02 or cap < .2 or not math.isfinite(mag):
            out[i] = (x, y, 0.)
            continue
        q = fence.clip((x, y), (x + length * (vx / mag), y + length * (vy / mag)))
        out[i] = (*q, speed) if math.hypot(q[0] - x, q[1] - y) > .10 else (x, y, 0.)
    return out


class Tracker(Protocol):
    """Replaceable system tier. Inputs [N,6], [N,3], [2,N,2], output [N,2]."""
    def reset(self, mission: Mission) -> None: ...
    def control(self, nav: Array, target: Array, prior_applied: Array) -> Array: ...


class Layer2Tracker:
    """§4 underactuated surge/yaw feedback with active idle regulation."""

    def reset(self, mission: Mission) -> None:
        self.n = len(mission.member_ids)

    def control(self, nav: Array, target: Array, prior_applied: Array) -> Array:
        """Measured [N,6] and delivered [N,3] to requested [N,2] in N and N m."""
        if nav.shape != (self.n, 6) or target.shape != (self.n, 3):
            raise ValueError("invalid control input size")
        requested = np.empty((self.n, 2))
        for i, (fix, w) in enumerate(zip(nav, target)):
            x, y, yaw, east, north, r = map(float, fix)
            tx, ty, accepted = map(float, w)
            c, s = math.cos(yaw), math.sin(yaw)
            u, v = c * east + s * north, c * north - s * east
            dx, dy = tx - x, ty - y
            if accepted <= .02 or math.hypot(dx, dy) <= .10:
                ud = rd = 0.
            else:
                err = math.atan2(dy, dx) - yaw
                beta = math.atan2(v, max(.22, u))
                ud = accepted * max(.28, math.cos(err))
                rd = max(-.70, min(.70, 3.3 * math.sin(err - .65 * beta)))
            a = min(.46, max(-.53, 3.6 * (ud - u)))
            requested[i, 0] = 7.2 * a - 12 * v * r + (4.2 + 6.8 * abs(u)) * u
            requested[i, 1] = .88 * 4.8 * (rd - r) + 4.8 * u * v + (1.65 + 2.2 * abs(r)) * r
        return requested


class SpeedService:
    """Delivered waypoints and the speed worker, with optional delayed or lost ACKs."""

    def __init__(self, initial: Array, cap: float, ack_delay_ticks: int | None = 0) -> None:
        if ack_delay_ticks is not None and (type(ack_delay_ticks) is not int or ack_delay_ticks < 0):
            raise ValueError("invalid speed ACK delay")
        self.cap, self.delay = cap, ack_delay_ticks
        self.target = initial.copy()
        self.accepted = initial[:, 2].copy()
        self.last_request = np.full(len(initial), -20, dtype=int)
        self.pending = np.zeros(len(initial))
        self.due = np.full(len(initial), -1, dtype=int)
        self.idle = self.accepted <= .02

    def tick(self, k: int, delivery: Array | None = None, *, hold: bool = False) -> Array:
        """One 20 ms tick. Idle cancels in-flight changes. Missing ACK stays pending."""
        if hold:
            self.idle[:] = True
            self.accepted[:] = -1.
            self.due[:] = -1
            self.target[:, 2] = 0.
            return self.target
        if delivery is not None:
            self.target[:, :2] = delivery[:, :2]
            self.idle = delivery[:, 2] <= .02
            self.accepted[self.idle] = -1.
            self.due[self.idle] = -1
            speed = np.clip(delivery[:, 2], .2, self.cap)
            eligible = ((~self.idle) & (self.due == -1) & (k - self.last_request >= 20)
                        & (abs(speed - self.accepted) >= .07 - 1e-12))
            self.last_request[eligible] = k
            self.pending[eligible] = speed[eligible]
            self.due[eligible] = k + self.delay if self.delay is not None else -2
        if delivery is not None or self.delay:
            done = (self.due >= 0) & (self.due <= k)
            self.accepted[done] = self.pending[done]
            self.due[done] = -1
            self.target[:, 2] = np.where(self.idle, 0., np.maximum(0., self.accepted))
        return self.target


@dataclass(slots=True)
class Supervisor:
    """Fail closed, cancel stale work, never turn an emergency HOLD into a pass."""
    mission: Mission
    reason: str | None = None
    stopped_ns: int | None = None
    decision_index: int = -1
    expiry_ns: int = 0
    last_capture_ns: int = -1
    hold_ack_ns: int | None = None
    mode_confirmed_ns: int | None = None
    rest_ns: int | None = None
    _slow_ticks: int = 0

    def stop(self, at_ns: int, reason: str) -> None:
        if self.reason is None:
            self.reason, self.stopped_ns, self.expiry_ns = reason, at_ns, at_ns

    def begin(self, obs: SensorObservation, *, healthy: bool = True) -> bool:
        """Check each required field before making the next policy call."""
        if self.reason is not None:
            return False
        try:
            validate_observation(obs, self.mission)
            if (not healthy or obs.decision_index != self.decision_index + 1
                    or min(v.position_m.capture_ns for v in obs.members) < self.last_capture_ns):
                raise ValueError("authority, sequence or capture regression")
        except (ValueError, TypeError, OverflowError):
            self.stop(obs.at_ns, "observation_or_authority")
            return False
        self.last_capture_ns = min(v.position_m.capture_ns for v in obs.members)
        self.decision_index = obs.decision_index
        self.expiry_ns = obs.at_ns + DECISION_NS
        return True

    def admit(self, cmd: FormationCommand, at_ns: int, *, healthy: bool = True) -> bool:
        """Called at acceptance and before each dispatch, with exclusive expiry."""
        if self.reason is not None:
            return False
        if not healthy:
            self.stop(at_ns, "authority")
        elif at_ns >= self.expiry_ns or at_ns < self.expiry_ns - DECISION_NS:
            self.stop(at_ns, "expired")
        else:
            try:
                validate_command(cmd, self.mission, self.decision_index)
            except (ValueError, TypeError, OverflowError):
                self.stop(at_ns, "invalid_command")
            else:
                if cmd.request_stop:
                    self.stop(at_ns, "planner")
        return self.reason is None

    def record_hold(self, k: int, nav: Array, *, acknowledged: bool, mode_confirmed: bool) -> None:
        """Software-only acknowledgements. Rest is a separate two-second observation."""
        if self.reason is None:
            return
        if acknowledged and self.hold_ack_ns is None:
            self.hold_ack_ns = k * 20_000_000
        if self.hold_ack_ns is not None and mode_confirmed and self.mode_confirmed_ns is None:
            self.mode_confirmed_ns = k * 20_000_000
        self._slow_ticks = self._slow_ticks + 1 if np.all(np.hypot(nav[:, 3], nav[:, 4]) < .06) else 0
        if self._slow_ticks >= 101 and self.rest_ns is None:
            self.rest_ns = k * 20_000_000

