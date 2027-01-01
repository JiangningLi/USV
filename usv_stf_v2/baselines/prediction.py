"""Shared reduced planner model, with no access to a physical state or tracker.

The input is the commanded speed and ENU course in local channel axes. A
first-order surge and a slower course response stand in for the waypoint
receiver. The water-relative plant, service threshold and drive quantization
are deliberately outside the forecast and remain in the physical evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .common import Array, Fix, norm, wrap


def polar(v: Array) -> Array:
    """Cartesian [...,2] to [speed, course] on the forward branch."""
    return np.stack((norm(v), np.arctan2(v[..., 1], v[..., 0])), axis=-1)


def cartesian(u: Array) -> Array:
    """Polar commands [...,2] to [east, north] in channel axes."""
    a = u[..., 1]
    return u[..., :1]*np.stack((np.cos(a), np.sin(a)), axis=-1)


def lag_response(times: Array, tau: float) -> Array:
    """Exact [H,H] ZOH response of a first-order lag on a variable grid."""
    elapsed = np.maximum(times[:, None] - np.r_[0., times[:-1]][None, :], 0.)
    exit_time = np.maximum(times[:, None]-times[None, :], 0.)
    return np.exp(-exit_time/tau)-np.exp(-elapsed/tau)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Node arrays [...,N,H,2] after each step, excluding the initial state."""
    speed_course: Array
    velocity: Array
    position: Array


class GuidanceModel:
    """Vectorized nonlinear prediction and analytic LTV Jacobian on one grid."""

    def __init__(self, times: Array) -> None:
        self.times = np.asarray(times, dtype=float)
        self.dt = np.diff(np.r_[0., times])
        if not np.all(self.dt > 0.):
            raise ValueError("prediction times must strictly increase")
        self.speed = lag_response(self.times, .48)
        self.course = lag_response(self.times, .73)
        self.initial = np.column_stack((1.-self.speed.sum(axis=1), 1.-self.course.sum(axis=1)))
        # Trapezoidal integral of velocity, with a separate initial coefficient.
        self.integral = np.tril(np.tile(self.dt*.5, (len(times), 1)))
        self.integral[:, :-1] += self.integral[:, 1:].copy()

    def rollout(self, f: Fix, controls: Array, bias: Array | None = None) -> Prediction:
        """Evaluate [...,N,H,2] commands. Bias [N,2] is a causal velocity residual."""
        start = polar(f.v)
        low = start[:, 0] < .08
        start[low, 1] = wrap(f.yaw[low])
        modes = np.stack((controls[..., 0] @ self.speed.T, controls[..., 1] @ self.course.T), -1)
        modes += start[:, None, :]*self.initial
        velocity = cartesian(modes)
        if bias is not None:
            velocity += bias[:, None, :]*(1.-self.initial[:, :1])
        position = f.p[:, None, :] + .5*self.dt[0]*f.v[:, None, :] + self.integral @ velocity
        return Prediction(modes, velocity, position)

    def sensitivity(self, nominal: Prediction, count: int) -> tuple[Array, Array]:
        """Velocity and position Jacobians [N,H,2,2*C] w.r.t. paired increments.

        Recompute sin/course and speed at every nominal node. Column order is
        d-speed(0), d-course(0), ..., d-speed(C-1), d-course(C-1).
        """
        s, a = nominal.speed_course[..., 0], nominal.speed_course[..., 1]
        cos, sin = np.cos(a), np.sin(a)
        arrival = np.tri(len(self.times), count)
        gamma = np.empty((*s.shape, 2, 2*count))
        gamma[..., ::2] = np.stack((cos, sin), -1)[..., None]*(self.speed @ arrival)[:, None, :]
        tangent = np.stack((-s*sin, s*cos), -1)
        gamma[..., 1::2] = tangent[..., None]*(self.course @ arrival)[:, None, :]
        projected = (self.integral @ gamma.reshape(*s.shape, -1)).reshape(gamma.shape)
        return gamma, projected


def chord_squared(start: Array, end: Array) -> Array:
    """Minimum squared relative separation along simultaneous chords [...,2]."""
    dx, dy = end[..., 0]-start[..., 0], end[..., 1]-start[..., 1]
    a = start[..., 0]*dx+start[..., 1]*dy
    t = np.clip(-a/np.maximum(1e-14, dx*dx+dy*dy), 0., 1.)
    return (start[..., 0]+t*dx)**2 + (start[..., 1]+t*dy)**2

