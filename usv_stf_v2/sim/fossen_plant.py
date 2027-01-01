"""Three-DOF ground-velocity Fossen plant and exact twin-screw actuator chain.

The vectorized equations work on NumPy arrays or differentiable torch tensors.
The compiled episode engine has a separate implementation checked against these
equations. Only issued surge force and yaw moment act on the eight-state plant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from .types import ChannelMap

if TYPE_CHECKING:
    import torch

Array = NDArray[np.float64]
X = TypeVar("X", Array, "torch.Tensor")
ARM = 0.14
LAG = 0.095
CONTROL_DT = 0.02
C0 = 0.015  # s/kg, loss coefficient of the declared effort proxy
RADIUS = 0.381


@dataclass(frozen=True, slots=True)
class Hydro:
    """Scalar multipliers for all masses/inertia, drag and actuator lag."""
    mass: float = 1.0
    damping: float = 1.0
    lag: float = 1.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.mass, self.damping, self.lag)):
            raise ValueError("nonpositive hydrodynamic scale")

    @property
    def masses(self) -> tuple[float, float, float, float]:
        return (6 * self.mass, 7.2 * self.mass, 12 * self.mass, 0.88 * self.mass)


@dataclass(frozen=True, slots=True)
class Environment:
    """Uniform current, gust and three-wave profile from audit §1.1.

    Distinguish genuine quiet water (all loads disabled) from a zero-scale
    historical run, which still has .003 m/s current and relative airflow.
    """
    current: float = 0.0
    wind: float = 0.0
    wave: float = 0.0
    phase: float = 0.0
    enabled: bool = False

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (self.current, self.wind, self.wave, self.phase)):
            raise ValueError("nonfinite environment")
        if not self.enabled and (self.current or self.wind or self.wave):
            raise ValueError("enable the disturbance profile explicitly")

    def flow(self, t: float) -> tuple[float, float, float, float]:
        """Inertial east/north velocity and its inertial time derivative."""
        if not self.enabled:
            return (0., 0., 0., 0.)
        a = 0.18 * t + self.phase
        return (0.003, self.current * (1 + 0.10 * math.sin(a)), 0.,
                0.018 * self.current * math.cos(a))

    def vector(self) -> Array:
        """ABI [5] in the compiled kernel's declared order."""
        return np.array((self.current, self.wind, self.wave, self.phase, float(self.enabled)))


def _ops(x: X) -> Any:
    if isinstance(x, np.ndarray):
        return np
    import torch
    if isinstance(x, torch.Tensor):
        return torch
    raise TypeError("expected numpy array or torch tensor")


def _stack(lib: Any, xs: tuple[Any, ...]) -> Any:
    return lib.stack(xs, axis=-1) if lib is np else lib.stack(xs, dim=-1)


def inverse_drive(force: X) -> X:
    """Desired [..,2] screw newtons to normalized pair before coupling."""
    xp = _ops(force)
    size = xp.abs(force)
    limits = xp.where(force >= 0, 26., 16.) if xp is np else 16. + 10. * (force >= 0).to(force.dtype)
    return xp.where(size < 1e-6, 0., xp.sign(force) * (25. + 375. * xp.clip(size / limits, 0., 1.)) / 400.)


def demands(generalized: X) -> X:
    """[..,2] surge N and yaw N m to unconstrained port/starboard N."""
    f, t = generalized[..., 0], generalized[..., 1] / ARM
    return _stack(_ops(generalized), ((f - t) * 0.5, (f + t) * 0.5))


def mix(screws: X) -> X:
    """[..,2] issued port/starboard N to surge N and yaw moment N m."""
    l, r = screws[..., 0], screws[..., 1]
    return _stack(_ops(screws), (l + r, ARM * (r - l)))


def quantize(applied: X) -> X:
    """Signed drive counts [..,2], round-to-nearest with ties to even."""
    xp = _ops(applied)
    return xp.round(400. * xp.clip(applied, -1., 1.))


def drive(applied: X) -> X:
    """Exact piecewise hard forward map, including both deadband endpoints."""
    n = quantize(applied)
    xp = _ops(applied)
    scale = xp.where(n >= 0., 26., -16.) if xp is np else -16. + 42. * (n >= 0.).to(n.dtype)
    return xp.clip((xp.abs(n) - 25.) / 375., 0., 1.) * scale


def _derivative(state: X, issued: X, t: float, hydro: Hydro, env: Environment) -> X:
    xp = _ops(state)
    x, y, psi, u, v, r, fu, nr = (state[..., k] for k in range(8))
    c, s = xp.cos(psi), xp.sin(psi)
    ve, vn = c * u - s * v, s * u + c * v
    ce, cn, ae, an = env.flow(t)
    cx, cy = c * ce + s * cn, c * cn - s * ce
    ax, ay = c * ae + s * an, c * an - s * ae
    uw, vw = u - cx, v - cy
    fx = fy = fr = 0.
    if env.enabled:
        dx, dy = 0.25 - ve, env.wind * (1 + 0.22 * math.sin(0.63 * t + env.phase)) - vn
        norm = xp.sqrt(dx * dx + dy * dy)
        wx, wy = (c * dx + s * dy) * norm, (c * dy - s * dx) * norm
        ze = zn = 0.
        for scale, angle, amp in ((1., 0., 0.32), (0.62, 0.42, 0.13), (0.39, -0.55, 0.08)):
            k = 2 * math.pi / (7.5 * scale)
            ke, kn = k * math.cos(env.phase + angle), k * math.sin(env.phase + angle)
            z = env.wave * amp * xp.cos(ke * x + kn * y - t * math.sqrt(9.81 * k))
            ze, zn = ze + ke * z, zn + kn * z
        zx, zy = c * ze + s * zn, c * zn - s * ze
        fx, fy, fr = 0.06 * wx - 6 * zx, 0.14 * wy - 9 * zy, 0.025 * wy + 1.1 * zx * zy
    m0, m1, m2, iz = hydro.masses
    d = hydro.damping
    du = d * (4.2 + 6.8 * xp.abs(uw)) * uw
    dv = d * (14. + 24. * xp.abs(vw)) * vw
    dr = d * (1.65 + 2.2 * xp.abs(r)) * r
    lag = LAG * hydro.lag
    return _stack(xp, (
        ve, vn, r,
        r * cy + ((m1 - m0) * ax + m2 * vw * r - du + fu + fx) / m1,
        -r * cx + ((m2 - m0) * ay - m1 * uw * r - dv + fy) / m2,
        ((m1 - m2) * uw * vw - dr + nr + fr) / iz,
        (issued[..., 0] - fu) / lag, (issued[..., 1] - nr) / lag,
    ))


def rhs(state: X, issued: X, t: float = 0., hydro: Hydro = Hydro(),
        env: Environment = Environment()) -> X:
    """Derivative [..,N,8] given physical states and issued loads [..,N,2]."""
    if state.shape[-1] != 8 or issued.shape != state.shape[:-1] + (2,):
        raise ValueError("expected matched [...,8] and [...,2]")
    return _derivative(state, issued, t, hydro, env)


def rk4_step(state: X, issued: X, dt: float = .005, *, t: float = 0.,
             hydro: Hydro = Hydro(), env: Environment = Environment()) -> X:
    """Fully differentiable RK4 on [..,N,8], same [..,N,2] held through all stages."""
    if not 0 < dt <= CONTROL_DT:
        raise ValueError("bad physics interval")
    k1 = rhs(state, issued, t, hydro, env)
    k2 = _derivative(state + .5 * dt * k1, issued, t + .5 * dt, hydro, env)
    k3 = _derivative(state + .5 * dt * k2, issued, t + .5 * dt, hydro, env)
    k4 = _derivative(state + dt * k3, issued, t + dt, hydro, env)
    return state + (dt / 6.) * (k1 + 2. * k2 + 2. * k3 + k4)


def imagine(initial: X, loads: X, rate_hz: int = 200, *, hydro: Hydro = Hydro(),
            env: Environment = Environment(), t0: float = 0.) -> X:
    """All [T+1,..,N,8] states for [T,..,N,2] physical issued loads at 50 Hz.

    Optimization works in issued load space. The discrete command quantizer is
    retained separately for hard replay and has no artificial gradient.
    """
    if rate_hz not in (200, 400):
        raise ValueError("physics rate must be 200 or 400 Hz")
    x, trajectory = initial, [initial]
    for k, load in enumerate(loads):
        for j in range(rate_hz // 50):
            x = rk4_step(x, load, 1 / rate_hz, t=t0 + k / 50 + j / rate_hz, hydro=hydro, env=env)
        trajectory.append(x)
    return _ops(initial).stack(trajectory)


def trim_state(xy: Array, speed: float, yaw: float = 0.) -> Array:
    """Still-water straight trim [N,8] at ENU positions [N,2]."""
    state = np.zeros((len(xy), 8))
    state[:, :2] = xy
    state[:, 2] = yaw
    state[:, 3] = speed
    state[:, 6] = (4.2 + 6.8 * abs(speed)) * speed
    return state


@dataclass(slots=True)
class Allocation:
    """One control interval, [N,2] unless indicated otherwise."""
    requested: Array  # surge N, yaw N m
    raw: Array  # normalized port, starboard after common limit
    correction: Array  # pre-saturation normalized additive terms
    applied: Array  # clipped, before integer conversion
    counts: Array
    screw_n: Array
    issued: Array  # surge N, yaw N m
    prior_applied: Array  # [2,N,2] oldest, newest
    common: Array  # [N], before individual clipping
    raw_jerk: Array
    applied_jerk: Array


class TwinScrew:
    """One allocation owner. Owns two samples per side and pre-clip common state."""

    def __init__(self, n: int, speed: float = 0.) -> None:
        self.n = n
        self.reset(speed)

    def reset(self, speed: float = 0., *, history: Array | None = None,
              common: Array | None = None, raw_history: Array | None = None) -> None:
        """New session uses trim/rest or explicit prior [2,N,2] and common [N]."""
        if (history is None) != (common is None):
            raise ValueError("history and pre-clip common must be restored together")
        if history is None:
            f = .5 * (4.2 + 6.8 * abs(speed)) * speed
            common = inverse_drive(np.full(self.n, f))
            history = np.broadcast_to(common[None, :, None], (2, self.n, 2))
        if (history.shape != (2, self.n, 2) or common.shape != (self.n,)
                or not np.isfinite(history).all() or not np.isfinite(common).all()
                or np.max(abs(history)) > 1 or np.max(abs(common)) > .75):
            raise ValueError("invalid reset history")
        self.common = common.copy()
        self.applied_history = history.copy()
        self.raw_history = (raw_history if raw_history is not None else history).copy()
        if self.raw_history.shape != history.shape or not np.isfinite(self.raw_history).all():
            raise ValueError("invalid raw history")
        self.correction_history = np.zeros_like(history)

    def allocate(self, requested: Array, correction: Array | None = None) -> Allocation:
        """Update coupled common slew exactly once per control tick."""
        requested = np.asarray(requested, dtype=float)
        if requested.shape != (self.n, 2) or not np.isfinite(requested).all():
            raise ValueError("expected finite [N,2] surge and yaw")
        q = inverse_drive(demands(requested))
        d = (q[:, 1] - q[:, 0]) * .5
        target = np.clip((q[:, 1] + q[:, 0]) * .5, -.75, .75)
        common = self.common + np.clip(target - self.common, -.012, .012)
        raw = np.stack((common - d, common + d), axis=1)
        if correction is None:
            correction = np.zeros_like(raw)
        if correction.shape != raw.shape or not np.isfinite(correction).all():
            raise ValueError("invalid pre-saturation correction")
        applied = np.clip(raw + correction, -1., 1.)
        screws = drive(applied)
        history = self.applied_history.copy()
        raw_jerk = (raw - 2 * self.raw_history[1] + self.raw_history[0]) / CONTROL_DT**2
        jerk = (applied - 2 * history[1] + history[0]) / CONTROL_DT**2
        self.common = common
        for h, new in ((self.applied_history, applied), (self.raw_history, raw),
                       (self.correction_history, correction)):
            h[0], h[1] = h[1].copy(), new
        return Allocation(requested.copy(), raw, correction.copy(), applied, quantize(applied),
                          screws, mix(screws), history, common.copy(), raw_jerk, jerk)


@dataclass(frozen=True, slots=True)
class Contact:
    """First colliding physics tick, and labels in the incident pair."""
    kind: str
    member: int
    other: int
    time_s: float
    gap_m: float


class FossenPlant:
    """Stateful offline integration with synchronous sweeps after every RK4 step.

    State tape [P+1,N,8], exogenous contact centres [P+1,M,2], radii [N] and
    [M]. Every interval row contains independent peer, traffic, bank and
    exclusion gaps, pair IDs and lagged-screw energy by RK4 quadrature.
    """

    def __init__(self, initial: Array, *, rate_hz: int = 200, duration_s: float = 1.,
                 hydro: Hydro | tuple[Hydro, ...] = Hydro(), env: Environment = Environment(),
                 chart: "ChannelMap | None" = None, radii: Array | None = None,
                 traffic_xy: Array | None = None, traffic_radii: Array | None = None,
                 c0: float = C0, trim_speed: float = 0.) -> None:
        from ._native import Kernel, survey_edges
        from .geometry import edges, inside

        n = len(initial)
        p = round(duration_s * rate_hz)
        if (rate_hz not in (200, 400) or p < 1 or abs(p / rate_hz - duration_s) > 1e-9
                or np.shape(initial) != (n, 8) or not n or not np.isfinite(initial).all()):
            raise ValueError("expected finite [N,8] with integral physical step count")
        if radii is None:
            radii = np.full(n, RADIUS)
        self.radii = np.ascontiguousarray(radii, dtype=float)
        self.traffic_radii = np.ascontiguousarray([] if traffic_radii is None else traffic_radii, dtype=float)
        if (not np.isfinite(self.radii).all() or not np.isfinite(self.traffic_radii).all()
                or np.any(self.radii <= 0.) or np.any(self.traffic_radii <= 0.)):
            raise ValueError("invalid radii")
        self.traffic = (np.empty((p + 1, 0, 2)) if traffic_xy is None
                        else np.ascontiguousarray(traffic_xy, dtype=float))
        if not np.isfinite(self.traffic).all():
            raise ValueError("invalid traffic")
        profiles = (hydro,) * n if isinstance(hydro, Hydro) else hydro
        hp = np.array([(h.mass, h.damping, h.lag) for h in profiles], dtype=float)
        self.states = np.empty((p + 1, n, 8))
        self.states[0] = initial
        self.rows = np.empty((p, 13))
        self.rate_hz, self.index = rate_hz, 0
        self.allocator = TwinScrew(n, trim_speed)
        self.kernel = Kernel(self.states, self.rows, self.traffic, self.radii, self.traffic_radii,
                             survey_edges(chart), hp, env.vector(), rate_hz, c0)
        self.contact: Contact | None = None
        self.kernel.advance(0, 0, np.zeros((n, 2)))
        if chart:
            for i, row in enumerate(self.states[0]):
                pt = float(row[0]), float(row[1])
                if not inside(pt, edges(chart.outer_en_m)):
                    self.rows[0, [2, 6, 10]] = -self.radii[i], i, -1
                for j, poly in enumerate(chart.static_exclusions_en_m):
                    if inside(pt, edges(poly)):
                        self.rows[0, [3, 7, 11]] = -self.radii[i], i, j
        self.initial_gaps = self.rows[0, :4].copy()
        if min(self.initial_gaps) <= 0.:
            self._impact(self.rows[0])

    @property
    def state(self) -> Array:
        """Current evaluator state, [N,8]. Never an observation."""
        return self.states[self.index]

    @property
    def time_s(self) -> float:
        return self.index / self.rate_hz

    def _impact(self, row: Array) -> None:
        k = int(np.argmin(row[:4]))
        self.contact = Contact(("peer", "traffic", "bank", "static")[k], int(row[k + 4]),
                               int(row[k + 8]), self.time_s, float(row[k]))

    def advance_issued(self, issued: Array, substeps: int | None = None) -> int:
        """Hold one [N,2] issued generalized load, stop at first collision or end."""
        if self.contact is not None or self.index >= len(self.rows):
            raise RuntimeError("advance after terminal event")
        steps = self.rate_hz // 50 if substeps is None else substeps
        if type(steps) is not int or steps <= 0 or steps > self.rate_hz // 50:
            raise ValueError("a command cannot cover more than 20 ms")
        steps = min(steps, len(self.rows) - self.index)
        issued = np.ascontiguousarray(issued, dtype=float)
        if not np.isfinite(issued).all():
            raise ValueError("nonfinite held load")
        hit = self.kernel.advance(self.index, steps, issued)
        self.index += hit or steps
        if hit:
            self._impact(self.rows[self.index - 1])
        return hit or steps

    def step(self, requested: Array, correction: Array | None = None) -> Allocation:
        """Issue one request through the shared hard drive and advance up to 20 ms."""
        if self.contact is not None or self.index >= len(self.rows):
            raise RuntimeError("step after terminal event")
        allocation = self.allocator.allocate(requested, correction)
        self.advance_issued(allocation.issued)
        return allocation

