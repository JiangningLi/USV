"""Finite software replay of two synthetic fixtures, strictly separated from the scored plant.

Ideal 50 Hz own navigation and a known 100 ms velocity-to-waypoint delay,
without packet loss. These assumptions are development controls. The planner
has no access to actuator states, scoring objects or the future branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

import fleet_geometry as fg
import shooting as dyn

Array = fg.Array
Step = Callable[[int, Array], Array]


@dataclass(frozen=True)
class StopMonitor:
    """Private evaluator. No contact geometry leaves this object for either controller."""

    length: float
    width: float
    contacts: Array | None = None

    def hit(self, tick: int, positions: Array) -> bool:
        """Check every simultaneous disk chord, two chart endpoints [2,N,2]."""
        if (
            positions[..., 0].min() <= 0.381
            or positions[..., 0].max() >= self.length - 0.381
            or abs(positions[..., 1]).max() >= self.width - 0.381
        ):
            return True
        n = positions.shape[1]
        i, j = np.triu_indices(n, 1)
        rel = positions[:, i] - positions[:, j]
        if self.contacts is not None:
            other = positions[:, :, None] - self.contacts[tick : tick + 2, None]
            rel = np.concatenate((rel, other.reshape(2, -1, 2)), axis=1)
        d = rel[1] - rel[0]
        f = np.clip(
            -np.einsum("ij,ij->i", d, rel[0]) / np.maximum(1e-30, np.einsum("ij,ij->i", d, d)),
            0.0,
            1.0,
        )
        return bool(np.hypot(*(rel[0] + d * f[:, None]).T).min() <= 0.762)


@dataclass(frozen=True)
class Tape:
    """[T+1,N,8] physical, [T,N,2] logs, [T//10,N,2] ENU, [T//5,N,3] dispatches."""

    state: Array
    raw: Array
    correction: Array
    applied: Array
    issued: Array
    velocity: Array
    dispatch: Array
    accepted_speed: Array
    trim_history: Array


def navigation(plant: Array) -> Array:
    """Ideal instantaneous receiver fix [N,6] = ENU xy, yaw, ENU ground velocity, yaw rate."""
    nav = plant[:, :6].copy()
    c, s = np.cos(nav[:, 2]), np.sin(nav[:, 2])
    u, v = plant[:, 3:5].T
    nav[:, 3], nav[:, 4] = c * u - s * v, c * v + s * u
    return nav


def dispatch(xy: Array, velocity: Array, box: Array) -> Array:
    """[N,2] fresh origin and decision to [N,3] waypoint and speed in rectangular inner fence."""
    mag = np.linalg.norm(velocity, axis=1)
    speed = np.minimum(mag, 1.15)
    ray = velocity / np.maximum(mag[:, None], 1e-12)
    length = np.where(speed > 0.05, np.clip(0.55 * speed, 0.75, 1.05), 0.55 * speed)
    inside = np.all((xy >= box[0]) & (xy <= box[1]), axis=1)
    reach = np.where(ray >= 0.0, box[1] - xy, xy - box[0])
    length = np.minimum(length, (reach / np.maximum(np.abs(ray), 1e-15)).min(1))
    move = inside & (length > 0.10) & (speed > 0.02)
    return np.column_stack((xy + (length * move)[:, None] * ray, speed * move))


def receiver(nav: Array, target: Array, previous: Array, coast_control: bool) -> tuple[Array, Array]:
    """One 20 ms waypoint tracker step. Input [N,6], [N,3], [N] prior common effort.

    Output [N,2] raw normalized screw effort before clipping and [N] new common effort.
    A zero speed request uses the same feedback law with zero rate and speed targets.
    The negative control applies zero desired screw effort at idle instead.
    """
    psi, ve, vn, r = nav[:, 2:].T
    c, s = np.cos(psi), np.sin(psi)
    u, v = c * ve + s * vn, c * vn - s * ve
    dx, dy = (target[:, :2] - nav[:, :2]).T
    yaw_err = np.arctan2(dy, dx) - psi
    idle = (target[:, 2] <= 0.02) | (np.hypot(dx, dy) <= 0.1)
    rd = np.clip(3.3 * np.sin(yaw_err - 0.65 * np.arctan2(v, np.maximum(0.22, u))), -0.70, 0.70)
    ud = target[:, 2] * np.maximum(0.28, np.cos(yaw_err))
    rd[idle], ud[idle] = 0.0, 0.0
    a = np.clip(3.6 * (ud - u), -0.53, 0.46)
    fu = 7.2 * a - 12 * v * r + (4.2 + 6.8 * abs(u)) * u
    nr = 0.88 * 4.8 * (rd - r) + 4.8 * u * v + (1.65 + 2.2 * abs(r)) * r
    sides = dyn.inverse(0.5 * np.column_stack((fu - nr / dyn.ARM, fu + nr / dyn.ARM)))
    if coast_control:
        sides[idle] = 0.0
    cstar = np.clip(sides.mean(1), -0.75, 0.75)
    common = previous + np.clip(cstar - previous, -0.012, 0.012)
    steer = (sides[:, 1] - sides[:, 0]) / 2
    return np.column_stack((common - steer, common + steer)), common


def operate(
    initial: Array,
    speed: float,
    propose: Step,
    duration_s: int,
    fence: Array,
    coast_control: bool,
    monitor: StopMonitor,
) -> Tape:
    """Ideal 5/10/50 Hz offline rollout. Realized traffic is deliberately absent.

    First dispatch 40 ms after cutoff, second at +100 ms, delivered at +100 and
    +160 ms respectively. At delivery the speed-service gate uses a simultaneous
    successful acknowledgement. Initial straight trim held until the first delivery.
    """
    n = len(initial)
    ticks = duration_s * 50
    states = np.zeros((ticks + 1, n, 8))
    states[0, :, :2] = initial
    states[0, :, 3] = speed
    states[0, :, 6] = drag = (4.2 + 6.8 * speed) * speed
    common = dyn.inverse(np.full(n, drag / 2))
    history = np.broadcast_to(common[None, :, None], (2, n, 2)).copy()
    trim = history.copy()
    raw = np.empty((ticks, n, 2))
    correction = np.zeros_like(raw)
    applied = np.empty_like(raw)
    issued = np.empty_like(raw)
    accepted = np.empty((ticks, n))
    proposals = np.empty((ticks // 10, n, 2))
    sent = np.empty((ticks // 5, n, 3))
    init = dispatch(initial, np.tile([speed, 0.0], (n, 1)), fence)
    last_request = np.full(n, -20)
    target = init.copy()
    cache = init[:, 2].copy()
    advance = dyn.transition()
    for k in range(ticks):
        nav = navigation(states[k])
        if k % 10 == 0:
            proposals[k // 10] = propose(k, nav.copy())
        if k % 10 in (2, 5):
            sent[k // 5] = dispatch(nav[:, :2], proposals[k // 10], fence)
        if k % 10 in (5, 8):
            delivery = sent[(k - 3) // 5]
            target[:, :2] = delivery[:, :2]
            q = np.clip(delivery[:, 2], 0.2, 1.15)
            idle = delivery[:, 2] <= 0.02
            change = (~idle) & (k - last_request >= 20) & (abs(q - cache) >= 0.07 - 1e-12)
            cache[change], last_request[change] = q[change], k
            cache[idle] = -1.0
            target[:, 2] = np.where(idle, 0.0, np.maximum(0.0, cache))
        accepted[k] = target[:, 2]
        raw[k], common = receiver(nav, target, common, coast_control)
        applied[k] = np.clip(raw[k] + correction[k], -1.0, 1.0)
        history[0], history[1] = history[1].copy(), applied[k]
        issued[k] = dyn.generalized(dyn.drive(history[1]))
        states[k + 1] = np.array(advance(states[k].T, issued[k].T)).T
        if monitor.hit(k, states[k : k + 2, :, :2]):
            # Retain the first impact endpoints and actual partial command history.
            nr = 2 * (k // 10) + int(k % 10 >= 2) + int(k % 10 >= 5)
            return Tape(
                states[: k + 2],
                raw[: k + 1],
                correction[: k + 1],
                applied[: k + 1],
                issued[: k + 1],
                proposals[: k // 10 + 1],
                sent[:nr],
                accepted[: k + 1],
                trim,
            )
    return Tape(states, raw, correction, applied, issued, proposals, sent, accepted, trim)


def smooth(z: Array) -> Array:
    """Quintic smoothstep, saturated outside [0,1]."""
    x = np.clip(z, 0.0, 1.0)
    return x**3 * (10.0 + x * (-15.0 + 6.0 * x))


def gate_reference(t: Array, layout: Array, split: float | None, sign: int) -> Array:
    """[T,N,2] labelled gate trajectory. sign=0 denotes a still-shared prefix."""
    x = 7.4 + 0.7 * t
    if split is None:
        x -= 0.0875 * np.minimum(t, 4.0) ** 2 + 0.7 * np.maximum(t - 4.0, 0.0)
        y = t * 0.0
    else:
        x -= 0.0875 * np.clip(t - 23.0, 0.0, 4.0) ** 2 + 0.7 * np.maximum(t - 27.0, 0.0)
        y = 1.12 * sign * (smooth((t - split) / (12.0 - split)) - smooth((t - 13.0) / 8.0))
    return layout[None] + np.column_stack((x, y))[:, None]


def refuge_reference(t: Array, offset: float) -> Array:
    """[T,N,2] folded brake and hold from 20 s, with local time t starting at zero."""
    h = np.clip(t, 0.0, 20.0)
    return (
        fg.fold()[None]
        + np.column_stack((15.5 + fg.U * h * (1 - h / 40.0), offset * smooth(h / 20.0)))[:, None]
    )


def proposal(
    k: int, nav: Array, ref: Callable[[Array], Array], rest: float, coast_control: bool
) -> Array:
    """[N,2] ENU proposal from a single snapshot and the already available reference."""
    t = k / 50
    a, b, c = ref(np.array([t, t + 0.1, t + 0.3]))
    if t >= rest:
        return np.zeros_like(a)
    mean = (c - b) / 0.2
    if coast_control:
        return mean + 1.25 * (a - nav[:, :2])
    # Euclidean projection onto zero or a legal positive speed in the forward half-plane.
    wish = mean + 0.82 * (a - nav[:, :2])
    norm = np.linalg.norm(mean, axis=1)
    unit = mean / np.maximum(norm[:, None], 1e-12)
    wish -= np.minimum(np.sum(wish * unit, axis=1), 0.0)[:, None] * unit
    mag = np.linalg.norm(wish, axis=1)
    move = (norm > 1e-12) & (mag > 0.10)
    return wish * (move * np.clip(mag, 0.20, 1.15) / np.maximum(mag, 1e-12))[:, None]


def gate_replay(
    layout: Array, effective: float | None, observations: dict[int, float], coast_control: bool = False
) -> Tape:
    """A signed transverse track velocity is first observable at its actual cutoff.

    Future samples live only in the delivery harness. Prior to the promised cutoff
    the policy evaluates the common prefix with no sign. No selection label is passed.
    """
    side = 0

    def propose(k: int, nav: Array) -> Array:
        nonlocal side
        received = observations.get(k)
        if received is not None:
            side = int(np.sign(received))
        if effective is not None and k / 50 + 0.1 >= effective - 1e-10 and not side:
            raise ValueError("missed required distinguishing observation")
        return proposal(
            k,
            nav,
            lambda t: gate_reference(t, layout, effective, side),
            4.0 if effective is None else 27.0,
            coast_control,
        )

    return operate(
        layout + [7.4, 0.0],
        0.7,
        propose,
        30,
        np.array([[0.0, -3.0], [32.0, 3.0]]),
        coast_control,
        StopMonitor(32.381, 3.381),
    )


def refuge_replay(offset: float, monitor: StopMonitor, coast_control: bool = False) -> Tape:
    """A known, fully specified plan already chosen at 18 s, applied from 20 s onward."""

    def propose(k: int, nav: Array) -> Array:
        return proposal(k, nav, lambda t: refuge_reference(t, offset), 20.0, coast_control)

    return operate(
        fg.fold() + [15.5, 0.0],
        fg.U,
        propose,
        220,
        np.array([[0.561, -3.439], [37.439, 3.439]]),
        coast_control,
        monitor,
    )


def moving_contacts(t: Array, traffic: list[dict[str, float]]) -> Array:
    """Scoring side only. [T] absolute times in the archived both-braking realization."""
    tracks = []
    for boat in traffic:
        h = np.clip(t - boat["brake"], 0.0, 12.0)
        area = (h * h - np.maximum(h - 4.0, 0.0) ** 2 - np.maximum(h - 8.0, 0.0) ** 2) / 8.0
        x = boat["s"] + boat["speed"] * t + (-boat["speed"] - 0.05) * area
        tracks.append(np.column_stack((x, boat["lateral"] + 0.0 * x)))
    return np.stack(tracks, axis=1)


def diagnostics(
    tape: Tape,
    reference: Array,
    start: float,
    contacts: Array | None = None,
    chart: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Score the first swept physical contact, discarding all unused suffix measurements.

    Geometry is the fixture's straight reach. Collision means touching disks or fence.
    """
    x = tape.state
    p = x[..., :2]
    i, j = np.triu_indices(p.shape[1], 1)
    peer = dyn.swept((p[:, i] - p[:, j])[None])[0].min(1)
    width = 4.0 if contacts is not None else 3.0 + 0.381
    length = 38.0 if contacts is not None else 32.0 + 0.381
    if chart is not None:
        length, width = chart
    bank = np.minimum(np.minimum(p[..., 0], length - p[..., 0]), width - abs(p[..., 1])).min(1) - 0.381
    bank = np.minimum(bank[1:], bank[:-1])
    gap = np.minimum(peer - 0.762, bank)
    if contacts is not None:
        rel = (p[:, :, None] - contacts[: len(p), None]).reshape(len(p), -1, 2)
        other = dyn.swept(rel[None])[0].min(1) - 0.762
        gap = np.minimum(gap, other)
    impact = bool(gap.min() <= 0.0)
    ticks = int(np.argmax(gap <= 0.0)) + 1 if impact else len(gap)
    r = slice(0, ticks + 1)
    speed = np.linalg.norm(x[r, :, 3:5], axis=-1)
    result = dict(
        impact=impact,
        final_s=start + ticks / 50,
        ticks=ticks,
        peer_m=float(peer[:ticks].min()),
        wall_m=float(bank[:ticks].min()),
        terminal_speed_mps=float(speed[-1].max()),
        max_speed_mps=float(speed.max()),
        max_yaw_radps=float(abs(x[r, :, 5]).max()),
        peak_sampled_error_m=float(np.linalg.norm(p[r] - reference[r], axis=-1).max()),
        last_two_s_rest=bool((speed[-101:] < 0.06).all()),
    )
    if contacts is not None:
        result["traffic_clearance_m"] = float(other[:ticks].min())
    return result


def switch_reference(t: Array, sol: dict[str, Any]) -> Array:
    """[T,N,2] fixed-fold nominal cruise, three rest-to-rest lateral moves, then a 4 s brake."""
    end = 82 / fg.U
    x = 4.0 + fg.U * (
        np.minimum(t, end) + np.clip(t - end, 0.0, 4.0) * (1 - np.clip(t - end, 0.0, 4.0) / 8.0)
    )
    delta = np.diff([0.0, *sol["height_m"], 0.0])
    events = np.r_[0.0, np.ravel(sol["overlap_s"]), end]
    y = np.zeros_like(t)
    for i, h in enumerate(delta):
        duration = events[2 * i + 1] - events[2 * i]
        ramp = sol["ramp_s"][i]
        dt = np.clip(t - events[2 * i], 0.0, duration)
        amp = sol["peak_mps"][i]
        y += np.sign(h) * np.where(
            dt < ramp,
            0.09 * dt**2,
            np.where(
                dt < duration - ramp, amp * (dt - ramp / 2.0), abs(h) - 0.09 * (duration - dt) ** 2
            ),
        )
    return fg.fold()[None] + np.column_stack((x, y))[:, None]


def switch_replay(sol: dict[str, Any], monitor: StopMonitor) -> Tape:
    """Known-track decision, starting already folded. Recovery is to the same labelled fold."""

    def propose(k: int, nav: Array) -> Array:
        return proposal(k, nav, lambda t: switch_reference(t, sol), 82 / fg.U + 4.0, False)

    return operate(
        fg.fold() + [4.0, 0.0],
        fg.U,
        propose,
        150,
        np.array([[0.561, -2.839], [89.439, 2.839]]),
        False,
        monitor,
    )
