"""Small, matched software-only propulsion test. No field, script or hidden truth input.

The optimization has explicit eight-state shooting nodes, two bounded screw commands
per hull and a second continuation. Every route uses the same pulse quantizer,
nonlinear plant, physical tick grid and swept-chord check. Bounds are finite in time.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
DT = 0.02
STEPS = 10
HORIZON = 4
ARM, TAU = 0.14, 0.095


def inverse(f: Array) -> Array:
    """From screw demand in N [...,2] to continuous normalized effort."""
    return np.where(
        abs(f) < 1e-6,
        0.0,
        np.sign(f) * (25 + 375 * np.minimum(1.0, abs(f) / np.where(f > 0, 26, 16))) / 400,
    )


def drive(a: Array) -> Array:
    """Actual rounded screw force in N [...,2]. IEEE nearest ties to even."""
    n = np.rint(400 * np.clip(a, -1, 1))
    return np.maximum(0.0, (abs(n) - 25) / 375) * np.where(n >= 0, 26.0, -16.0)


def generalized(f: Array) -> Array:
    """[...,(port,starboard)] N to [...,(surge,yaw)] N,Nm."""
    return np.stack((f[..., 0] + f[..., 1], ARM * (f[..., 1] - f[..., 0])), axis=-1)


def mix(request: Array, previous: Array) -> Array:
    """[N,2] force/moment to bounded port/starboard efforts with common slew."""
    left = 0.5 * (request[:, 0] - request[:, 1] / ARM)
    right = 0.5 * (request[:, 0] + request[:, 1] / ARM)
    a = inverse(np.column_stack((left, right)))
    c = np.clip(a.mean(1), -0.75, 0.75)
    c = previous + np.clip(c - previous, -0.60 * DT, 0.60 * DT)
    d = 0.5 * (a[:, 1] - a[:, 0])
    return np.clip(np.column_stack((c - d, c + d)), -1.0, 1.0)


def rhs(
    x: Array,
    f: Array,
    current: tuple[float, float] = (0.0, 0.0),
    derivative: tuple[float, float] = (0.0, 0.0),
    loads: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Array:
    """Independent NumPy Fossen RHS [N,8], [N,2] issued generalized loads, uniform current."""
    psi, u, v, r, tu, tr = x[:, 2:].T
    c, s = np.cos(psi), np.sin(psi)
    cx, cy = c * current[0] + s * current[1], c * current[1] - s * current[0]
    ax, ay = c * derivative[0] + s * derivative[1], c * derivative[1] - s * derivative[0]
    ur, vr = u - cx, v - cy
    du = r * cy + (1.2 * ax + 12 * vr * r - (4.2 + 6.8 * abs(ur)) * ur + tu + loads[0]) / 7.2
    dv = -r * cx + (6 * ay - 7.2 * ur * r - (14 + 24 * abs(vr)) * vr + loads[1]) / 12
    dr = (-4.8 * ur * vr - (1.65 + 2.2 * abs(r)) * r + tr + loads[2]) / 0.88
    return np.column_stack(
        (c * u - s * v, s * u + c * v, r, du, dv, dr, (f[:, 0] - tu) / TAU, (f[:, 1] - tr) / TAU)
    )


def rk4(x: Array, f: Array, h: float = DT) -> Array:
    """NumPy independent zero-flow replay of [N,8] with held [N,2] generalized loads."""
    k1 = rhs(x, f)
    k2 = rhs(x + h * k1 / 2, f)
    k3 = rhs(x + h * k2 / 2, f)
    k4 = rhs(x + h * k3, f)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@lru_cache(None)
def transition() -> ca.Function:
    """Differentiable zero-flow 20 ms RK4 for one [8] state, [2] generalized load."""
    x, command = ca.SX.sym("state", 8), ca.SX.sym("wrench", 2)

    def f(z: ca.SX) -> ca.SX:
        yaw, u, v, r, a, b = ca.vertsplit(z)[2:]
        return ca.vertcat(
            u * ca.cos(yaw) - v * ca.sin(yaw),
            v * ca.cos(yaw) + u * ca.sin(yaw),
            r,
            (12 * v * r - (4.2 + 6.8 * ca.fabs(u)) * u + a) / 7.2,
            (-7.2 * u * r - (14 + 24 * ca.fabs(v)) * v) / 12,
            (-4.8 * u * v - (1.65 + 2.2 * ca.fabs(r)) * r + b) / 0.88,
            (command[0] - a) / TAU,
            (command[1] - b) / TAU,
        )

    k1 = f(x)
    k2 = f(x + DT * k1 / 2)
    k3 = f(x + DT * k2 / 2)
    k4 = f(x + DT * k3)
    return ca.Function("rk", [x, command], [x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])


@dataclass(frozen=True)
class Pulse:
    """Manufactured local estimate, prior effort and public planning bounds.

    state [N,8], history [2,N,2] oldest first, goals [branches,H,N,4] (p,v ENU),
    walls [N,F,3] rows (ax,ay,c) with a.p <= c, tracks [M,5] rows (px,py,vx,vy,J).
    The last branch is the local braking continuation, never an infinite refuge.
    """

    state: Array
    history: Array
    goals: Array
    walls: Array
    tracks: Array
    floor: float


def pulse(
    jets: Array, walls: Array, tracks: Array, floor: float, alternate: Array | None = None
) -> Pulse:
    """Construct a quiet-water trim estimate and compatible shared prefix from [H+1,N,4]."""
    n = jets.shape[1]
    x = np.zeros((n, 8))
    x[:, :2] = jets[0, :, :2]
    x[:, 2] = np.arctan2(jets[0, :, 3], jets[0, :, 2])
    x[:, 3] = np.linalg.norm(jets[0, :, 2:], axis=1)
    x[:, 6] = (4.2 + 6.8 * x[:, 3]) * x[:, 3]
    # History holds applied normalized inputs after clipping and before PWM quantization.
    history = np.repeat(inverse(np.tile(x[:, 6, None] / 2, (1, 2)))[None], 2, axis=0)
    branches = 2 if alternate is None else 3
    goals = np.repeat(jets[None, 1:], branches, axis=0)
    # Both alternatives are identical through one full 200 ms decision.
    h = (np.arange(HORIZON) * STEPS * DT)[:, None, None]
    v = jets[1, :, 2:]
    direction = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    goals[-1, ..., :2] = jets[1, :, :2] + h * v - 0.05 * h * h * direction
    goals[-1, ..., 2:] = v - 0.10 * h * direction
    if alternate is not None:
        if alternate.shape != jets.shape or not np.array_equal(alternate[:2], jets[:2]):
            raise ValueError("alternatives must share the first control interval")
        goals[1] = alternate[1:]
    return Pulse(x, history, goals, walls, tracks.reshape(-1, 5), floor)


def box(n: int, xmin: float, xmax: float, height: float) -> Array:
    """Four eroded halfspaces repeated for N hulls [N,4,3]."""
    return np.tile(
        np.array([[-1.0, 0.0, -xmin], [1.0, 0.0, xmax], [0.0, -1.0, height], [0.0, 1.0, height]]),
        (n, 1, 1),
    )


@lru_cache(None)
def replay_function(n: int) -> ca.Function:
    """[8,N] and [2,N] held wrench to [8,10*N] exact numerical tick states."""
    x, f = ca.MX.sym("x", 8, n), ca.MX.sym("f", 2, n)
    states = []
    z = x
    for _ in range(STEPS):
        z = transition()(z, f)
        states.append(z)
    return ca.Function("micro", [x, f], [ca.horzcat(*states)])


def tracker(x: Array, goal: Array, previous: Array) -> Array:
    """Sampled inverse-dynamics tracking for direct pulse diagnostic [N,8] x [N,4].

    The matched diagnostic conservatively holds each effort over ten ticks.
    The design document specifies the normal 50 Hz software tracker.
    """
    psi, u, v, r = x[:, 2:6].T
    vgoal = goal[:, 2:] + 1.25 * (goal[:, :2] - x[:, :2] - 0.2 * goal[:, 2:])
    course = np.arctan2(vgoal[:, 1], vgoal[:, 0])
    uref = np.cos(psi) * vgoal[:, 0] + np.sin(psi) * vgoal[:, 1]
    rref = np.clip(3.3 * np.sin(course - psi - 0.65 * np.arctan2(v, np.maximum(0.22, u))), -0.70, 0.70)
    surge = 7.2 * np.clip(2.0 * (uref - u), -0.53, 0.46) - 12 * v * r + (4.2 + 6.8 * abs(u)) * u
    yaw = 0.88 * 4.8 * (rref - r) + 4.8 * u * v + (1.65 + 2.2 * abs(r)) * r
    return mix(np.column_stack((surge, yaw)), previous)


def replay(p: Pulse, effort: Array | None = None) -> tuple[Array, Array]:
    """Recompute quantized branches. Return [B,41,N,8] and [B,H,N,2]."""
    b, h, n = p.goals.shape[:3]
    x = np.empty((b, h * STEPS + 1, n, 8))
    x[:, 0] = p.state
    actions = np.empty((b, h, n, 2))
    step = replay_function(b * n)
    previous = np.tile(p.history[-1].mean(1), b)
    for i in range(h):
        start = x[:, i * STEPS].reshape(b * n, 8)
        a = (
            tracker(start, p.goals[:, i].reshape(b * n, 4), previous)
            if effort is None
            else effort[:, i].reshape(b * n, 2)
        )
        actions[:, i] = a.reshape(b, n, 2)
        f = generalized(drive(a))
        tape = np.asarray(step(start.T, f.T)).T.reshape(STEPS, b, n, 8)
        x[:, i * STEPS + 1 : (i + 1) * STEPS + 1] = tape.swapaxes(0, 1)
        previous = a.mean(1)
    return x, actions


def swept(rel: Array) -> Array:
    """Simultaneous chord minima [B,T,pair] from relative positions [B,T+1,pair,2]."""
    a, v = rel[:, :-1], np.diff(rel, axis=1)
    lam = np.clip(-np.sum(a * v, axis=-1) / np.maximum(np.sum(v * v, axis=-1), 1e-30), 0, 1)
    return np.linalg.norm(a + lam[..., None] * v, axis=-1)


def check_pulse(p: Pulse, x: Array, efforts: Array) -> dict[str, Any]:
    """First failing interval by branch. A diagnostic prediction is not an executed trial."""
    b, t, n = x.shape[:3]
    i, j = np.triu_indices(n, 1)
    xy = x[..., :2]
    wall = p.walls[None, None, :, :, 2] - np.einsum("btnd,nfd->btnf", xy, p.walls[..., :2])
    stat = (wall / np.linalg.norm(p.walls[..., :2], axis=-1)).min(axis=(2, 3))
    clear = np.minimum(
        np.minimum(stat[:, 1:], stat[:, :-1]), swept(xy[:, :, i] - xy[:, :, j]).min(2) - p.floor
    )
    if len(p.tracks):
        o = p.tracks[None, :, :2] + np.arange(t)[:, None, None] * DT * p.tracks[None, :, 2:4]
        d = (xy[:, :, :, None] - o[None, :, None]).reshape(b, t, -1, 2)
        clear = np.minimum(clear, (swept(d) - np.tile(p.tracks[:, 4], n)).min(2))
    u = efforts.mean(axis=3)
    u0 = np.broadcast_to(p.history[-1].mean(1), (b, 1, n))
    slew = float(abs(np.diff(np.concatenate((u0, u), axis=1), axis=1)).max())
    shared = np.array_equal(efforts[:, 0], np.repeat(efforts[:1, 0], b, axis=0))
    ok = (
        shared
        and abs(efforts).max() <= 1 + 1e-8
        and abs(u).max() <= 0.75 + 1e-8
        and slew <= 0.012 + 1e-8
        and np.linalg.norm(x[..., 3:5], axis=-1).max() <= 1.15
        and abs(x[..., 5]).max() <= np.pi / 4
        and clear.min() >= 0
    )
    return dict(
        valid=bool(ok),
        shared=shared,
        horizon_s=(t - 1) * DT,
        hulls=n,
        branches=b,
        min_chord_margin_m=float(clear.min()),
        max_common_change=slew,
        bad_tick=[int(np.argmax(a < 0) + 1) if (a < 0).any() else None for a in clear],
        first_efforts=efforts[0, 0].tolist(),
        first_issued=generalized(drive(efforts[0, 0])).tolist(),
        terminal_speed_mps=np.linalg.norm(x[:, -1, :, 3:5], axis=-1).max(1).tolist(),
        max_position_error_m=float(
            np.linalg.norm(x[:, STEPS::STEPS, :, :2] - p.goals[..., :2], axis=-1).max()
        ),
    )


def prediction_check(p: Pulse) -> dict[str, Any]:
    return check_pulse(p, *replay(p))


@lru_cache(None)
def problem(n: int, branches: int, contacts: int, walls: int) -> tuple[ca.Function, Array, Array, int]:
    """Direct multiple shooting. One shared node, then separate alternatives and a brake.

    A parameterized graph is built once for each dimensionality. The smooth-segment
    prediction uses unrounded drives. Actual acceptance uses the exact hard replay.
    """
    opt: list[ca.MX] = []
    pars: list[ca.MX] = []
    cons: list[ca.MX] = []
    lower: list[float] = []
    upper: list[float] = []

    def par(name: str, m: int, k: int) -> ca.MX:
        a = ca.MX.sym(name, m, k)
        pars.append(ca.vec(a))
        return a

    def constrain(v: ca.MX, lo: float, hi: float) -> None:
        cons.append(ca.vec(v))
        lower.extend([lo] * v.numel())
        upper.extend([hi] * v.numel())

    x0 = par("initial", 8, n)
    effort0 = par("previous", 2, n)
    bank = par("chart", 3, walls * n)
    tracks = par("tracks", 5, contacts)
    floor = par("floor", 1, 1)
    x_pre, a_pre = x0, effort0
    shared_x, shared_a = x0, effort0
    cost = 0
    order = [(0, 0)] + [(k, j) for j in range(branches) for k in range(1, HORIZON)]
    for idx, (k, j) in enumerate(order):
        if k == 1:
            x_pre, a_pre = shared_x, shared_a
        desired = par("target", 4, n)
        a = ca.MX.sym("a", 2, n)
        x = ca.MX.sym("x", 8, n)
        opt.extend((ca.vec(a), ca.vec(x)))
        common = 0.5 * (a[0, :] + a[1, :])
        constrain(a, -1.0, 1.0)
        constrain(common, -0.75, 0.75)
        constrain(common - 0.5 * (a_pre[0, :] + a_pre[1, :]), -0.012, 0.012)

        # Differentiable positive-part approximation only in the NLP model.
        # The acceptance replay below still clips, rounds and zeros |count|<=25.
        def positive(z: ca.MX) -> ca.MX:
            return 0.5 * (z + ca.sqrt(z**2 + 0.008**2))

        force = (26 * positive(a - 0.0625) - 16 * positive(-a - 0.0625)) / 0.9375
        cmd = ca.vertcat(force[0, :] + force[1, :], ARM * (force[1, :] - force[0, :]))
        y = replay_function(n)(x_pre, cmd)[:, -n:]
        constrain(x - y, 0.0, 0.0)
        constrain(x[3, :] ** 2 + x[4, :] ** 2, -np.inf, 1.15**2)
        constrain(x[5, :], -np.pi / 4, np.pi / 4)
        for i, l in combinations(range(n), 2):
            constrain(ca.sumsqr(x[:2, i] - x[:2, l]) - floor**2, 0.0, np.inf)
        for i in range(n):
            facets = bank[:, i * walls : (i + 1) * walls]
            constrain(x[:2, i].T @ facets[:2, :] - facets[2, :], -np.inf, 0.0)
            for l in range(contacts):
                o = tracks[:2, l] + ((k + 1) * DT * STEPS) * tracks[2:4, l]
                constrain(ca.sumsqr(x[:2, i] - o) - tracks[4, l] ** 2, 0.0, np.inf)
        c, s = ca.cos(x[2, :]), ca.sin(x[2, :])
        vel = ca.vertcat(c * x[3, :] - s * x[4, :], s * x[3, :] + c * x[4, :])
        cost += (
            20 * ca.sumsqr(x[:2, :] - desired[:2, :])
            + ca.sumsqr(vel - desired[2:, :])
            + 0.35 * ca.sumsqr(a - a_pre)
            + 0.002 * ca.sumsqr(x[5, :])
        )
        if idx == 0:
            shared_x, shared_a = x, a
        x_pre, a_pre = x, a
    nlp = dict(x=ca.vertcat(*opt), p=ca.vertcat(*pars), f=cost, g=ca.vertcat(*cons))
    solver = ca.nlpsol(
        "fleet",
        "ipopt",
        nlp,
        {
            "print_time": False,
            "error_on_fail": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": 50,
            "ipopt.tol": 1e-7,
            "ipopt.constr_viol_tol": 1e-8,
            "ipopt.bound_relax_factor": 0.0,
            "ipopt.mu_strategy": "adaptive",
            "expand": True,
        },
    )
    return solver, np.array(lower), np.array(upper), nlp["x"].numel()


def shooting(p: Pulse) -> dict[str, Any]:
    """Solve state/input NLP from local feedback start, replay every quantized pulse and fallback."""
    b, h, n = p.goals.shape[:3]
    solver, lo, hi, variables = problem(n, b, len(p.tracks), p.walls.shape[1])
    xs, us = replay(p)
    order = [(0, 0)] + [(k, j) for j in range(b) for k in range(1, h)]
    init = np.concatenate([np.r_[us[j, k].ravel(), xs[j, (k + 1) * STEPS].ravel()] for k, j in order])
    context = [p.state, p.history[-1], p.walls, p.tracks, np.array([p.floor])]
    context.extend(p.goals[j, k] for k, j in order)
    sol = solver(x0=init, lbg=lo, ubg=hi, p=np.concatenate([v.ravel() for v in context]))
    stats = solver.stats()
    values = np.asarray(sol["x"]).reshape(len(order), -1)
    violation = np.asarray(sol["g"]).ravel()
    error = float(max(0.0, np.max(lo - violation), np.max(violation - hi)))
    for row, (k, j) in zip(values, order):
        us[j, k] = row[: 2 * n].reshape(n, 2)
    us[:, 0] = us[0, 0]
    result = check_pulse(p, *replay(p, us))
    result.update(
        optimizer=str(stats["return_status"]),
        converged=bool(stats["success"]),
        iterations=int(stats["iter_count"]),
        variables=variables,
        constraints=len(lo),
        max_nlp_violation=error,
        objective=float(sol["f"]),
    )
    result["valid"] = result["valid"] and stats["success"] and error <= 1e-7
    return result
