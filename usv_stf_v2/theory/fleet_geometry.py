"""Reference-level fleet tests. Arrays have one row per physical label, with no ghost hulls."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import hypot, isqrt, pi, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from causal import solve_sides

Array = NDArray[np.float64]
U, ERODE, GUARD, V = 0.575, 0.561, 1.477, 0.32
D0, H = 1.25 * sqrt(3), 0.456


def fit(template: Array, positions: Array) -> tuple[Array, Array, Array]:
    """Return centre [2], linear map [2,2], residual [N,2] by QR/SVD on [N,3]."""
    if template.shape != positions.shape or template.ndim != 2 or template.shape[1] != 2:
        raise ValueError("matching labelled N by 2 layouts required")
    b = np.column_stack((template - template.mean(0), np.ones(len(template))))
    a, _, rank, _ = np.linalg.lstsq(b, positions, rcond=None)
    if rank != 3:
        raise ValueError("nominal template needs rank 3, use station order for collinear templates")
    return a[-1], a[:2].T, positions - b @ a


def closest(p: Array) -> tuple[float, int, int]:
    """All N(N-1)/2 instantaneous centre distances for [N,2]."""
    i, j = np.triu_indices(len(p), 1)
    d = np.linalg.norm(p[i] - p[j], axis=1)
    k = int(d.argmin())
    return float(d[k]), int(i[k]), int(j[k])


def pentagon() -> tuple[Array, Array]:
    """Adversarial [5,2] nominal and second-harmonic perturbed layouts."""
    a = np.arange(5) * (2 * pi / 5)
    x = 1.25 * np.column_stack((np.cos(a), np.sin(a)))
    return x, x + 0.30 * np.column_stack((np.cos(2 * a), np.sin(2 * a)))


def recovery(x: Array, y: Array, floor: float = 1.05) -> dict[str, Any]:
    """Never certify recovery from a common map fit. Inputs [N,2]."""
    _, a, z = fit(x, y)
    d, i, j = closest(y)
    return dict(
        map_error=float(np.linalg.norm(a - np.eye(2), 2)),
        residual_max_m=float(np.linalg.norm(z, axis=1).max()),
        residual_rms_m=float(np.sqrt((z * z).sum() / len(z))),
        max_slot_error_m=float(np.linalg.norm(x - y, axis=1).max()),
        closest_pair=[i, j],
        minimum_m=d,
        peer_floor_ok=d >= floor,
        pairs=len(y) * (len(y) - 1) // 2,
    )


def v_layout(k: int) -> Array:
    """Centred equal-step V [2k+1,2], tip-to-tip label order through vertex."""
    j = np.arange(-k, k + 1, dtype=float)
    p = np.column_stack((-np.abs(j), j))
    return p - p.mean(0)


def span(k: int, w: float, d: float, affine: bool) -> float:
    """Sharp span for 2k+1 labels in an eroded strip under the stated width condition."""
    if k < 1 or not 0 < w <= sqrt(3) * d / 2:
        raise ValueError("outside strip theorem")
    return 2 * k * sqrt(d * d - (w / (k if affine else 1)) ** 2)


def opening(
    k: int, w: float, d: float, length: float, speed: float, interval: float, affine: bool
) -> dict[str, Any]:
    """No deployment assumption. Closed eroded constraints, independent axial cap."""
    width = span(k, w, d, affine)
    if length < width or speed <= 0:
        raise ValueError("no simultaneous-occupancy argument")
    h = (length + width) / speed
    j = np.arange(-k, k + 1)
    y = w * (np.abs(j) / k - 0.5) if affine else w * (-1.0) ** (j + k) / 2
    p = np.column_stack(((j - k) * width / (2 * k), y))
    _, _, z = fit(v_layout(k), p)
    return dict(
        duration_s=h,
        span_m=width,
        min_peer_m=closest(p)[0],
        max_nonaffine_m=float(np.linalg.norm(z, axis=1).max()),
        entry_s=[] if interval < h else [0.0, interval - h],
        positions_m=p.tolist(),
    )


def throat_cut(angle_radius_deg: Q, matrix_radius: Q, shift_radius: Q, station_radius: Q) -> Q | None:
    """Rational lower bound at 61 s, north, in a FREE box about +30 degrees.

    Norms are radian angle (from degrees), map spectral, row residual and
    centroid station errors. sqrt(3) is enclosed by exact integer arithmetic.
    Return None if simultaneous applicability is not proved or deficit <= 0.
    """
    if min(angle_radius_deg, matrix_radius, shift_radius, station_radius) < 0:
        raise ValueError("nonnegative radii")
    err = Q(5, 4) * (Q(22, 7) * angle_radius_deg / 180 + matrix_radius) + shift_radius
    q = Q(isqrt(3 * 10**24), 10**12)
    root = (q, q + Q(1, 10**12))
    s = 4 + Q(23, 40) * 61
    bank_dx = max(abs(s - Q(5, 8) * r - 38) for r in root) + err + station_radius
    gap = max(abs(s - (72 + Q(5, 4) * r - Q(23, 40) * 61)) for r in root) + err + station_radius
    if bank_dx > Q("0.55") or gap >= Q("1.477"):
        return None
    radicand = Q("1.477") ** 2 - gap**2
    cap_below = Q(isqrt(int(radicand * 10**24)), 10**12)
    # Traffic hull 2 requires b >= cap + 1.25 - err. Bank hull 1 imposes upper bound.
    deficit = cap_below + Q(5, 4) - err - (Q("3.75") - Q(".561") - Q(5, 8) + err)
    return deficit if deficit > 0 else None


def throat_partition() -> dict[str, Any]:
    """Cover [30,40] at t=61. Grow a certified prefix by interval bisection.

    Nominal A=I, Z=0, arbitrary schedules satisfying the four box radii at
    this time. A candidate at the right endpoint must still be constructed.
    """
    lo, hi = Q(0), Q(10)
    args = (Q(".005"), Q(".005"), Q(".005"))
    for _ in range(12):
        mid = (lo + hi) / 2
        if throat_cut(mid, *args) is None:
            hi = mid
        else:
            lo = mid
    gap = throat_cut(lo, *args)
    if gap is None:
        raise ArithmeticError("no certified prefix")
    return dict(
        covered_deg=[30, float(30 + lo)],
        reserve_m=float(gap),
        remaining_deg=[float(30 + lo), 40],
        time_s=61,
        hulls=[2, 1],
        fixed30_deficit_m=float(throat_cut(Q(0), Q(0), Q(0), Q(0)) or 0),
    )


def hermite(knots: Array, h: float) -> Array:
    """[T+1,N,4] Cartesian jets to [T,4,N,2] cubic Bernstein controls."""
    p, v = knots[..., :2], knots[..., 2:]
    return np.stack((p[:-1], p[:-1] + v[:-1] * (h / 3), p[1:] - v[1:] * (h / 3), p[1:]), axis=1)


def dot(a: Array, b: Array) -> Array:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def support(p: Array, a: Array, b: Array) -> float:
    """Lower separation by projecting whole Bezier hulls [T,C,N,2] from edge [2]."""
    m = p.mean(1)
    ab = b - a
    f = np.clip(dot(m - a, ab) / float(ab @ ab), 0, 1)
    n = m - (a + f[..., None] * ab)
    length = np.hypot(n[..., 0], n[..., 1])
    if np.any(length == 0):
        return 0.0
    n /= length[..., None]
    return float(np.min(dot(p, n[:, None]) - np.maximum(dot(a, n), dot(b, n))[:, None]))


def radial(p: Array) -> float:
    """Projected lower bound against origin, [T,C,N,2]."""
    m = p.mean(1)
    return float(
        np.min(dot(p, m[:, None]) / np.maximum(1e-100, np.hypot(m[..., 0], m[..., 1]))[:, None])
    )


def chart() -> Array:
    """Closed twelve-edge [13,2] short-throat chart, gates included."""
    x = np.array([0, 35.55, 37.45, 38.55, 40.45, 76])
    y = np.array([4.7, 4.7, 3.75, 3.75, 4.7, 4.7])
    top, bottom = np.column_stack((x, y)), np.column_stack((x[::-1], -y[::-1]))
    return np.vstack((top, bottom, top[0]))


def orientation(angle_deg: float) -> Array:
    """Generate one post-hoc development family [1334,3,4] from its public geometric formula.

    No measured response, archived knots or optimized baseline solutions are inputs.
    """
    t = np.arange(1334, dtype=float) / 10

    def ease(delay: float, length: float) -> tuple[Array, Array]:
        z = np.clip((t - delay) / length, 0.0, 1.0)
        return z**3 * (10.0 - 15 * z + 6 * z * z), (30.0 / length) * z * z * (1 - z) ** 2

    def rise(delay: float) -> tuple[Array, Array]:
        z = np.clip((t - delay) / 3.0, 0.0, 1.0)
        return 3.0 * (z**3 - 0.5 * z**4) + np.maximum(t - delay - 3.0, 0.0), z * z * (3 - 2 * z)

    deploy, a = ease(0.0, 18.0)
    recover, b = ease(94.0, 18.0)
    phi = np.deg2rad(angle_deg * (deploy - recover)[:, None] + np.arange(3) * 120.0)
    omega = np.deg2rad(angle_deg * (a - b))[:, None]
    dx, dy = 1.25 * np.cos(phi), 1.25 * np.sin(phi)
    left, v1 = rise(48.5)
    right, v2 = rise(58.5)
    down, v3 = ease(74.0, 20.0)
    y, vy = 0.2735 * (left - right) - 2.735 * down, 0.2735 * (v1 - v2) - 2.735 * v3
    z = np.clip((t - 113.3) / 10.0, 0.0, 1.0)
    rounding = 118.3 * U - 68.0
    x = 4 + U * np.minimum(t, 113.3) + 10 * U * (z - 0.5 * z * z) - rounding * z * z * (3 - 2 * z)
    vx = U * (1 - z) - rounding * 0.6 * z * (1 - z)
    return np.stack(
        (x[:, None] + dx, y[:, None] + dy, vx[:, None] - omega * dy, vy[:, None] + omega * dx), axis=-1
    )


def check_cruise(knots: Array) -> dict[str, Any]:
    """Numerical Bernstein screen for original +40 mission, no visibility of future driver."""
    p = hermite(knots, 0.1)
    edges = chart()
    bank = min(support(p, a, b) for a, b in zip(edges[:-1], edges[1:])) - ERODE
    t = (np.arange(len(p))[:, None] + np.arange(4) / 3) * 0.1
    rel = p.copy()
    rel[..., 0] -= (72 + D0 - U * t)[..., None]
    near = (rel[..., 0].min(1) <= GUARD) & (rel[..., 0].max(1) >= -GUARD)
    north = float(rel[..., 1].min(1)[near].min())
    traffic = radial(rel) - GUARD
    i, j = np.triu_indices(p.shape[2], 1)
    peer = radial(p[:, :, i] - p[:, :, j])
    v = np.diff(p, axis=1) * 30
    a = np.diff(v, axis=1) * 20
    speed = float(np.hypot(v[..., 0], v[..., 1]).max())
    acceleration = float(np.hypot(a[..., 0], a[..., 1]).max())
    x, y = v[:1133, :, None], a[:1133, None]
    den = dot(x, v[:1133, None]).min(axis=(1, 2))
    if den.min() <= 0:
        raise ArithmeticError("zero ground speed on transit")
    turn = float(np.max(np.abs(x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]).max(axis=(1, 2)) / den))
    cruise = float(np.max(abs(v[:1133, ..., 0].mean(axis=2) - U)))
    initial = np.all((p[0, 0, :, 0] > 0) & (p[0, 0, :, 0] < 35.55) & (np.abs(p[0, 0, :, 1]) < 4.7))
    hold = np.max(abs(knots[-101:, :, :2] - knots[0, :, :2] - [68, 0])) < 1e-10
    ok = (
        initial
        and hold
        and bank > 0
        and traffic > 0
        and north > 0
        and peer >= 1.41
        and speed <= 0.95
        and acceleration <= 0.18
        and turn < pi / 4 - 0.43
        and cruise <= 1e-10
    )
    return dict(
        verified=bool(ok),
        station_error_mps=cruise,
        bank_m=bank,
        traffic_m=traffic,
        minimum_peer_m=peer,
        min_north_m=north,
        speed_mps=speed,
        acceleration_mps2=acceleration,
        turn_radps=turn,
        unbraked_s=68 / U,
        end_s=(len(knots) - 1) * 0.1,
    )


def fold() -> Array:
    """Three archived tangent offsets [3,2]. Used only as a fixture."""
    half = sqrt(D0 * D0 / 4 - H * H)
    length = half + hypot(1.875, half)
    return np.array([[2 * length / 3, 0], [half - length / 3, H], [-half - length / 3, -H]])


@dataclass(frozen=True)
class PairTracks:
    """Two public constant-track hypotheses. No run seed or future braking mark."""

    start: float
    offset: float
    speed: float
    separation: float


def cap(dt: float, closing: float) -> float:
    """Exact formula for circular cap convolved with a V-rate cone."""
    dt = abs(dt)
    if dt <= GUARD * V / (closing * hypot(closing, V)):
        return sqrt(GUARD**2 - (closing * dt) ** 2)
    return GUARD * hypot(1, V / closing) - V * dt


def switch_cuts(z: PairTracks, pos: Array) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
    """Continuous conservative T8 rate test. [N,2] fixed offsets. Cut only necessary violations.

    The constant lower bound on bank room suffices to construct the winner.
    At abeam time the *outer* 4 m half-width suffices to reject the wrong sides.
    For other scenes this may leave a gap. Never infer safe bank fit from an outer test.
    """
    a = U + z.speed
    n = len(pos)
    times = [(z.start + j * z.separation - 4 - x) / a for j in range(2) for x, _ in pos]
    base = [(-1) ** j * z.offset - y for j in range(2) for _, y in pos]
    if min(times) <= GUARD / a or max(times) + GUARD / a >= 82 / U:
        raise ValueError("cap truncated")
    reasons: list[dict[str, Any]] = []
    for i, m in enumerate(base):
        for side in (1, -1):
            k = int(np.argmax(side * pos[:, 1]))
            deficit = side * (m + pos[k, 1]) + GUARD + ERODE - 4
            if deficit > 1e-10:
                reasons.append(
                    dict(
                        pair=(side * (i + 1), 0),
                        at_s=times[i],
                        deficit_m=deficit,
                        contact=i // n,
                        contact_slot=i % n,
                        bank_slot=k,
                    )
                )
        for j, h in enumerate(base):
            if i == j:
                continue
            deficit = m - h + 2 * cap((times[j] - times[i]) / 2, a)
            if deficit > 1e-10:
                reasons.append(
                    dict(
                        pair=(i + 1, -j - 1),
                        at_s=[times[i], times[j]],
                        deficit_m=deficit,
                        contact=[i // n, j // n],
                        contact_slot=[i % n, j % n],
                    )
                )
    return [r["pair"] for r in reasons], reasons


def trapezoid(distance: float, duration: float, acc: float) -> tuple[float, float] | None:
    """Exact symmetric bang/coast/bang velocity from rest to rest, piecewise quadratic b."""
    delta = duration**2 - 4 * abs(distance) / acc
    if delta < 0:
        return None
    ramp = (duration - sqrt(delta)) / 2
    peak = acc * ramp
    return (peak, ramp) if peak <= V else None


def switch(z: PairTracks, use_scc: bool) -> dict[str, Any]:
    """Construct and continuously bound a two-contact switch, including both wings."""
    pos = fold()
    n = len(pos)
    clauses, reasons = switch_cuts(z, pos)
    k = 2 * n
    if use_scc:
        signs = solve_sides(k, clauses)
    else:
        choices = [
            sign
            for sign in product((-1, 1), repeat=k)
            if all(sign[abs(g) - 1] * g < 0 or (h and sign[abs(h) - 1] * h < 0) for g, h in clauses)
        ]
        signs = choices[0] if choices else None
    if signs is None:
        return dict(status="excluded", reasons=reasons)
    same = solve_sides(k, clauses + [(1, -n - 1), (-1, n + 1)])
    if any(len(set(signs[j * n : (j + 1) * n])) > 1 for j in range(2)):
        return dict(status="unresolved", reasons=reasons)
    side = signs[0], signs[n]
    # A constant plateau covers the full union of overlap times of each contact.
    mid = (z.start + np.arange(2)[:, None] * z.separation - 4 - pos[:, 0]) / (U + z.speed)
    begin = mid.min(1) - GUARD / (U + z.speed)
    end = mid.max(1) + GUARD / (U + z.speed)
    reserve = 0.01
    height = [
        s * (max(s * ((-1) ** j * z.offset - pos[:, 1])) + GUARD + reserve) for j, s in enumerate(side)
    ]
    duration = [float(begin[0]), float(begin[1] - end[0]), float(82 / U - end[1])]
    distances = np.diff([0.0, *height, 0.0])
    a = 0.18
    ramps = [trapezoid(float(d), h, a) if h > 0 else None for d, h in zip(distances, duration)]
    room = 3.4 - ERODE - max(map(abs, height)) - H
    ok = (
        all(r is not None for r in ramps)
        and room > 0
        and closest(pos)[0] >= 1.41
        and 4 + min(pos[:, 0]) > ERODE
        and 86 + max(pos[:, 0]) < 90 - ERODE
        and a / U < pi / 4 - 0.43
        and hypot(U, V) < 0.95
    )
    return dict(
        status="constructed" if ok else "unresolved",
        signs=list(signs),
        height_m=height,
        overlap_s=np.column_stack((begin, end)).tolist(),
        peak_mps=[r[0] if r else None for r in ramps],
        ramp_s=[r[1] if r else None for r in ramps],
        bank_m=room,
        overlap_lateral_reserve_m=reserve,
        same_excluded=same is None,
        count_components=k,
        reasons=reasons,
    )


def forecast(packets: Array, lag: float = 6.0) -> Array:
    """From delivered history [time,2+4M] build [min/max, intercept/slope,M,2].

    The hidden brake time is never used. Prior westward travel is straight, with a
    possible later displacement in [0,lag] east. Bound slopes jointly across fixes.
    """
    if (
        packets.ndim != 2
        or not len(packets)
        or packets.shape[1] < 6
        or (packets.shape[1] - 2) % 4
        or not np.all(np.isfinite(packets))
    ):
        raise ValueError("report shape")
    rx, t = packets[:, 0], packets[:, 1]
    if np.any(t < 0) or np.any(t > rx) or np.any(np.diff(t) < 0) or np.any(np.diff(rx) < 0) or lag < 0:
        raise ValueError("acquisition order or lag")
    keep = np.r_[True, np.diff(t) > 0]
    if np.any(packets[1:, 2:][~keep[1:]] != packets[:-1, 2:][~keep[1:]]):
        raise ValueError("changed duplicate")
    t = t[keep]
    data = packets[keep, 2:].reshape(len(t), -1, 4)
    p, v = data[..., :2], data[..., 2:]
    ep, ev = 0.0555000001, 0.0350000001
    lo, hi = v.max(0) - ev, v.min(0) + ev
    if len(t) > 1:
        i, j = np.triu_indices(len(t), 1)
        dt = (t[j] - t[i])[:, None, None]
        dp = p[j] - p[i]
        lo = np.maximum(lo, ((dp - 2 * ep) / dt).max(0))
        hi = np.minimum(hi, ((dp + 2 * ep) / dt).min(0))
    if np.any(lo > hi):
        raise ValueError("inconsistent history")
    low = (p - t[:, None, None] * lo).max(0) - ep - 1e-10
    high = (p - t[:, None, None] * hi).min(0) + ep + 1e-10
    high[:, 0] += lag
    return np.array([[low, lo], [high, hi]])


def refuge(packets: Array, expiry: float = 240.0, horizon: float = 240.0) -> dict[str, Any]:
    """Approach, brake, stationary tube check from a delivered 18 s prefix. No truth arguments."""
    if not len(packets) or packets[-1, 0] > 18.0 or 18.0 - packets[-1, 1] > 0.5:
        raise ValueError("post-cutoff or stale history")
    if not 40 <= horizon <= 240.0 or not 18 <= expiry <= 240.0:
        raise ValueError("invalid horizon or unsupported validity extension")
    env = forecast(packets)
    pos = fold()
    station = 21.25
    q = 1.422  # r_h+r_o+0.48+E. Track uncertainty already in the rectangles.
    max_offset = 4 - ERODE - max(abs(pos[:, 1]))
    ax = float(np.min(env[0, 0, :, 0] + 40 * env[0, 1, :, 0]) - station - max(pos[:, 0]) - q)
    # During 18..20, remaining deployment is inside |xi|<=2.5, |eta|<=1.25.
    pre = float(np.min(env[0, 0, :, 0] + 20 * env[0, 1, :, 0]) - 15.5 - 2.5 - q)
    u = -env[1, 1, :, 0]
    if np.any(u <= 0) or ax <= 0 or pre <= 0:
        return dict(status="unresolved", expiry_s=expiry)
    t = (env[1, 0, :, 0] - station - pos[:, 0, None]) / u
    options = []
    for side in (-1, 1):
        beta, a = side * env[int(side > 0), :, :, 1]
        if np.any(a < 0) or t.min() < 40:
            return dict(status="unresolved", expiry_s=expiry)
        demand = beta + a * t - side * pos[:, 1, None] + q * np.hypot(1, a / u)
        i, j = np.unravel_index(demand.argmax(), demand.shape)
        options.append((float(demand[i, j]), side, int(i), int(j)))
    need, side, i, j = min(options)
    target = (max_offset + need) / 2
    # Exact velocity and acceleration upper bounds for quadratic stop and quintic translation.
    lateral = target * 1.875 / 20
    acceleration = hypot(U / 20, target * 10 / sqrt(3) / 400)
    # vy/vx = c z²(1-z), z=(t-20)/20. For z >= 3/4 the speed decreases below .30.
    rate = (1.5 * target / U) / 20 / 3
    tail_speed = hypot(U / 4, 1.5 * target * 9 / 256)
    swept = (
        need < max_offset
        and 0 <= target
        and lateral <= V
        and hypot(U, lateral) <= 0.95
        and acceleration <= 0.18
        and rate < pi / 4 - 0.43
        and tail_speed < 0.30
        and station + max(pos[:, 0]) + ERODE < 38
        and closest(pos)[0] >= 1.41
    )
    status = "protected_reference" if swept and expiry >= horizon else "unresolved"
    return dict(
        status=status,
        side=side,
        station_m=station,
        offset_m=side * target,
        bank_reserve_m=max_offset - target,
        signed_traffic_reserve_m=target - need,
        historical_edge_reserve_m=2.982999 - need,
        pre_brake_axial_reserve_m=pre,
        approach_axial_reserve_m=ax,
        expiry_s=expiry,
        hold_from_s=40.0,
        active_hull=i,
        active_contact=j,
        lateral_mps=lateral,
        vector_acc_mps2=acceleration,
        transit_course_rate_radps=rate,
        low_speed_tail_mps=tail_speed,
    )
