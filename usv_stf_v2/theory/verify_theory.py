#!/usr/bin/env python3
"""Independent checks for the Phase 2 derivations and the three small CPU prototypes.

No field links. Numerical regression is distinct from formal proof. With --lean,
also kernel-check Proofs.lean in a Lean 4.19.0 environment containing mathlib v4.19.0.
"""

from __future__ import annotations

import argparse
import ast
import tempfile
import csv
import hashlib
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import route_benchmark as bench
import causal as ca
import control_replay as cr
import contingency as co
import fleet_geometry as fg
import shooting as dyn
import numpy as np
import scipy
from scipy.optimize import linprog

HERE, DATA = bench.HERE, bench.ARCHIVE
Row = dict[str, Any]


def check(test: Any, reason: str) -> None:
    """Always active, even under python -O."""
    if not test:
        raise AssertionError(reason)


def files(name: str) -> list[dict[str, str]]:
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def rigorous_cruise(knots: fg.Array) -> Row:
    """Exact integer separating projections and derivative bounds, all 1333 cubic segments.

    The rational axis is chosen heuristically but tested exactly. Controls are
    scaled without rounding the binary64 jet. The irrational traffic origin is
    enclosed by squaring rational endpoints. No archived clearance label is read.
    """
    # Scaling by 30 absorbs the 0.1/3 Hermite coefficient. 1e12 absorbs SI decimals.
    bits = max(float(x).as_integer_ratio()[1].bit_length() - 1 for x in knots.flat)
    scale = (1 << bits) * 30 * 10**12

    def lift(x: float) -> int:
        a, b = float(x).as_integer_ratio()
        check(scale % (30 * b) == 0, "dyadic scaling")
        return a * (scale // b)

    def mm(x: str) -> int:
        a = Q(x) * scale
        check(a.denominator == 1, "decimal scaling")
        return int(a)

    def sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
        return a[0] - b[0], a[1] - b[1]

    def dot(a: tuple[int, int], b: tuple[int, int]) -> int:
        return a[0] * b[0] + a[1] * b[1]

    def det(a: tuple[int, int], b: tuple[int, int]) -> int:
        return a[0] * b[1] - a[1] * b[0]

    def diff(points: list[tuple[int, int]], factor: int) -> list[tuple[int, int]]:
        return [(factor * (a[0] - b[0]), factor * (a[1] - b[1])) for a, b in zip(points[1:], points)]

    def separated(pts: list[tuple[int, int]], a: tuple[int, int], b: tuple[int, int], r: int) -> bool:
        # n points from the closest point on edge [a,b] to the control mean.
        m = (sum(x for x, y in pts) - 4 * a[0], sum(y for x, y in pts) - 4 * a[1])
        ab = sub(b, a)
        den = max(1, dot(ab, ab))
        lam = max(0, min(dot(m, ab), 4 * den))
        normal = (m[0] * den - lam * ab[0], m[1] * den - lam * ab[1])
        gap = min(dot(p, normal) for p in pts) - max(dot(a, normal), dot(b, normal))
        return gap > 0 and gap**2 > dot(normal, normal) * r**2

    xx = list(map(mm, ("0", "35.55", "37.45", "38.55", "40.45", "76")))
    yy = list(map(mm, ("4.7", "4.7", "3.75", "3.75", "4.7", "4.7")))
    points = list(zip(xx, yy))
    points += [(x, -y) for x, y in reversed(points)] + [points[0]]
    edges = list(zip(points[:-1], points[1:]))
    a0 = mm("2.165063509461")
    check(a0**2 < 75 * scale**2 // 16 < (a0 + scale // 10**12) ** 2, "sqrt(3) enclosure")
    vstat = mm(".575")
    # Independent rounded-down thresholds. Include a 1 pm traffic-origin guard.
    bank, traffic, peer = mm(".5817"), mm("1.4939") + scale // 10**12, mm("2.165")
    jets = [[tuple(map(lift, hull)) for hull in row] for row in knots]
    for x, y, _, _ in jets[0]:
        check(0 < x < xx[1] and abs(y) < yy[0], "initial inside")
    z = (0, 0)
    count = 0
    for k, (p, q) in enumerate(zip(jets[:-1], jets[1:])):
        curves = []
        station = [0, 0, 0]
        for (x, y, u, v), (a, b, c, d) in zip(p, q):
            curve = [(x, y), (x + u // 30, y + v // 30), (a - c // 30, b - d // 30), (a, b)]
            curves.append(curve)
            check(all(separated(curve, j, l, bank) for j, l in edges), f"bank {k}")
            rel = [
                (r - 72 * scale - a0 + vstat * (3 * k + i) // 30, s) for i, (r, s) in enumerate(curve)
            ]
            check(separated(rel, z, z, traffic), f"traffic {k}")
            if min(x for x, _ in rel) <= traffic and max(x for x, _ in rel) >= -traffic:
                check(min(y for _, y in rel) > 0, "north side")
                count += 1
            speed = diff(curve, 30)
            acc = diff(speed, 20)
            for j, w in enumerate(speed):
                station[j] += w[0]
                check(dot(w, w) < mm(".665") ** 2 and abs(w[1]) < mm(".274"), "velocity")
            check(max(dot(w, w) for w in acc) < mm(".137") ** 2, "acceleration")
            if k < 1133:
                den = min(dot(w, v) for w in speed for v in speed)
                num = max(abs(det(w, v)) for w in speed for v in acc)
                check(1000 * num < 229 * den, "course rate on nonzero-speed arc")
            elif k >= 1233:
                check(max(dot(w, w) for w in speed) == 0, "hold")
            else:
                check(all(w[1] == 0 and w[0] >= 0 for w in speed), "straight brake")
        if k < 1133:
            check(all(abs(w - 3 * vstat) <= 3 * scale // 10**12 for w in station), "cruise")
        for a, b in itertools.combinations(curves, 2):
            check(separated([sub(x, y) for x, y in zip(a, b)], z, z, peer), "peer")
        e1, e2 = [[sub(x, y) for x, y in zip(a, curves[0])] for a in curves[1:]]
        check(min(det(u, v) for u in e1 for v in e2) > 4 * scale**2, "label order")
    check(count > 0 and len(knots) == 1334, "exposure")
    return dict(
        cubics=len(knots) - 1,
        hull_curves=3 * (len(knots) - 1),
        bank_tests=3 * len(edges) * (len(knots) - 1),
        bank_excess_m_gt=0.0207,
        traffic_excess_m_gt=0.0169,
        peer_m_gt=2.165,
        station_tolerance_mps=1e-12,
        speed_mps_lt=0.665,
        acceleration_mps2_lt=0.137,
        transit_turn_radps_lt=0.229,
        method="integer Bernstein projection of exact binary64 jets",
    )


def cell_checks() -> Row:
    box = fg.throat_partition()
    check(33 < box["covered_deg"][1] < 34 and box["reserve_m"] > 0, "cell range")
    check(fg.throat_cut(Q(10), Q(0), Q(0), Q(0)) is None, "free orientation false exclusion")
    check(fg.throat_cut(Q(1), Q(0), Q(0), Q(1)) is None, "invalid shared activity")
    # Deliberately perturb all box dimensions. A supporting sample never proves the cut.
    rng = np.random.default_rng(852)
    r = 12000
    theta = np.deg2rad(30 + rng.uniform(-1.0, 1.0, r) * (box["covered_deg"][1] - 30))
    cs, sn = np.cos(theta), np.sin(theta)
    rot = np.stack((cs, -sn, sn, cs), -1).reshape(-1, 2, 2)
    a = rng.normal(size=(r, 2, 2))
    a = np.eye(2) + 0.005 * a / np.linalg.norm(a, ord=2, axis=(1, 2))[:, None, None]
    p = np.array([[1.25, 0], [-0.625, fg.D0 / 2], [-0.625, -fg.D0 / 2]])
    pos = np.einsum("nij,kj->nki", rot @ a, p)
    err = rng.normal(size=pos.shape)
    # Independent row errors deliberately enlarge the admissible residual set.
    pos += 0.005 * err / np.linalg.norm(err, axis=2, keepdims=True)
    pos[..., 0] += 4 + 61 * 0.575 + rng.uniform(-0.005, 0.005, (r, 1))
    gap = pos[:, 2, 0] - (72 + fg.D0 - 61 * 0.575)
    lo = np.sqrt(1.477**2 - gap**2) - pos[:, 2, 1]
    hi = 3.75 - 0.561 - pos[:, 1, 1]
    check(max(abs(pos[:, 1, 0] - 38)) < 0.55 and min(lo - hi) >= box["reserve_m"], "cut witness")
    return dict(**box, numerical_trials=r, sampled_deficit_min_m=float(min(lo - hi)))


def independent_lp(
    parents: list[int], times: list[float], bounds: list[tuple[float, float]], rate: float = 1.0
) -> bool:
    """Direct edge difference inequalities. No metric or pair enumeration."""
    n = len(times)
    rows = []
    rhs = []
    for i in range(1, n):
        a = np.zeros(n)
        a[i], a[parents[i]] = 1.0, -1.0
        rows.extend((a, -a))
        rhs.extend([rate * (times[i] - times[parents[i]])] * 2)
    s = linprog(np.zeros(n), A_ub=rows, b_ub=rhs, bounds=bounds, method="highs")
    check(s.status in (0, 2), f"LP inconclusive {s.message}")
    return bool(s.success)


def difference_graph(parent: list[int], times: list[float], bounds: list[tuple[float, float]]) -> bool:
    """All-pairs shortest paths with an added zero vertex. Negative cycles reject."""
    n = len(times)
    d = np.full((n + 1, n + 1), np.inf)
    np.fill_diagonal(d, 0.0)
    for i, (lo, hi) in enumerate(bounds):
        d[-1, i], d[i, -1] = hi, -lo
        if i:
            j = parent[i]
            d[i, j] = d[j, i] = times[i] - times[j]
    for i in range(n + 1):
        d = np.minimum(d, d[:, i, None] + d[None, i, :])
    return bool(np.diag(d).min() >= 0)


def tree_exhaustion() -> Row:
    """Replay all 1,024 assignments and all 128 graph decisions of the audit."""
    rng = np.random.default_rng(20270101)
    parent, times = [0, 0, 0, 1, 1, 2, 2], [0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    dist = ca.metric(parent, times)
    admitted = graphs = 0
    for rep in range(128):
        centers = np.r_[0, rng.integers(-7, 8, size=6)] / 4
        half = np.r_[0, rng.integers(1, 7, size=6)] / 4
        fc, fh = rng.integers(-5, 6, size=3) / 4, rng.integers(1, 5, size=3) / 4
        lo, hi = centers - half, centers + half
        lower = [ca.Bound(j, x) for j, x in enumerate(lo)]
        upper = [ca.Bound(j, x) for j, x in enumerate(hi)]
        for k, i in enumerate((1, 2, 5)):
            lower.append(ca.Bound(i, fc[k] + fh[k], k + 1))
            upper.append(ca.Bound(i, fc[k] - fh[k], -k - 1))
        sol = ca.select(3, dist, 1, lower, upper)
        good = set()
        for signs in itertools.product((-1, 1), repeat=3):
            left, right = lo.copy(), hi.copy()
            for k, i in enumerate((1, 2, 5)):
                if signs[k] > 0:
                    left[i] = max(left[i], fc[k] + fh[k])
                else:
                    right[i] = min(right[i], fc[k] - fh[k])
            intervals = list(zip(left, right))
            feasible = independent_lp(parent, times, intervals)
            cycle = difference_graph(parent, times, intervals)
            path = np.max(left[:, None] - np.array(dist), axis=0)
            check(feasible == cycle == bool((path <= right).all()), f"pair v LP {rep}")
            if feasible:
                good.add(signs)
                admitted += 1
        check((sol.sides is not None) == bool(good), "SCC vs enumeration")
        if sol.sides is not None:
            check(sol.sides in good and sol.path is not None, "graph assignment")
            b = np.asarray(sol.path)
            check(np.all(abs(b[:, None] - b[None, :]) <= dist), "envelope rate")
            check(
                all(not ca.active(a.guard, sol.sides) or b[a.node] >= a.value for a in lower), "lower"
            )
            check(
                all(not ca.active(a.guard, sol.sides) or b[a.node] <= a.value for a in upper), "upper"
            )
            graphs += 1
    check((admitted, graphs) == (75, 62), "registered audit denominators")
    return dict(
        assignments=1024,
        feasible=admitted,
        graphs=128,
        satisfiable=graphs,
        oracle="independent HiGHS LP and difference-constraint negative cycles",
    )


def fork_lp(bounds: list[list[tuple[float, float]]], knots: list[float], r: float) -> bool:
    """Two distinct variables per knot, explicit prefix equalities up through the split."""
    times = sorted(set(knots + [r]))
    n = len(times)
    ini = np.eye(2 * n)
    out = []
    b = []
    for k in (0, 1):
        for i, t in enumerate(times):
            out.append(bounds[k][knots.index(t)] if t in knots else (None, None))
            if i:
                b.extend([times[i] - times[i - 1]] * 2)
    diff = np.diff(ini.reshape(2, n, 2 * n), axis=1).reshape(-1, 2 * n)
    matrix = np.stack((diff, -diff), axis=1).reshape(-1, 2 * n)
    eq = (ini[:n] - ini[n:])[: times.index(r) + 1]
    sol = linprog(
        np.zeros(2 * n),
        A_ub=matrix,
        b_ub=b,
        A_eq=eq,
        b_eq=np.zeros(len(eq)),
        bounds=out,
        method="highs",
    )
    check(sol.status in (0, 2), "independent deadline LP")
    return bool(sol.success)


def deadlines() -> Row:
    rng = np.random.default_rng(20270102)
    successes = shared = 0
    for case in range(64):
        y = rng.integers(-4, 5, (2, 3)).cumsum(1)
        w = rng.integers(0, 4, (2, 3))
        bounds = [[(0.0, 0.0), *zip((y[j] - w[j]) / 4, (y[j] + w[j]) / 4)] for j in (0, 1)]
        low = [ca.Atom.point(j, t, float(a)) for j in (0, 1) for t, (a, _) in enumerate(bounds[j])]
        high = [ca.Atom.point(j, t, float(b)) for j in (0, 1) for t, (_, b) in enumerate(bounds[j])]
        rmax, _, _ = ca.latest_split(0, Q(3), Q(1), low, high)
        check(rmax is not None, "individual feasible")
        shared += int(rmax == 3)
        for k in range(25):
            good = fork_lp(bounds, [0.0, 1.0, 2.0, 3.0], k / 8)
            check(good == (Q(k, 8) <= rmax), f"deadline LP {case} {k}")
            successes += int(good)
    check((successes, shared) == (881, 8), "audit count reproduced")
    # On [1,3] a constant floor 1 opposes a cap .25 only at t=2 on the other branch.
    # Both interval endpoints are innocuous. The limiting pair approaches (1.25,2).
    lower = ca.Atom(0, Q(1), Q(3), Q(0), Q(1))
    upper = ca.Atom.point(1, 2, Q(1, 4))
    limit = ca.pair_threshold(lower, upper, Q(1))
    check(limit is not None and limit.threshold == Q(5, 4), "strict active interior")
    check(
        all(ca.pair_threshold(ca.Atom.point(0, t, 1), upper, Q(1)) is None for t in (1, 3)),
        "endpoint control",
    )
    check(
        ca.pair_threshold(ca.Atom.point(0, 1, 1), ca.Atom.point(1, 2, 0), Q(1)) is None,
        "strict activation",
    )
    each = [ca.Atom.point(j, 0, 0) for j in (0, 1)]
    check(
        ca.latest_split(0, Q(1), Q(1), [*each, ca.Atom.point(0, 1, 2)], each)[0] is None,
        "per-world contradiction",
    )
    check(bench.scalar_replay(Q(3, 2))["deficit_m"] == 1, "clairvoyant false positive")
    check(bench.scalar_replay(Q(1))["path_m"] == [0, 0, 1, -1], "equality path")
    return dict(
        lp_cases=1600,
        feasible=successes,
        entire_path_shared=shared,
        interior_limit_s=1.25,
        minimal_split_s=1.0,
        late_deficit_m=1.0,
    )


def weighted_sides() -> Row:
    """Joint side/branch deadlines on continuous affine pieces vs independent LP at all knots."""
    rng = np.random.default_rng(331248)
    total = active = 0
    # The LP interpolates each linearly varying bound at the union of all endpoints and the split.
    # This oracle does not use pair_threshold, graph cuts, or metric cones.
    for _ in range(25):
        pieces: list[tuple[int, int, int, int, Q, Q, int]] = []
        for j in (0, 1):
            pieces += [(j, 0, 0, sign, Q(0), Q(0), 0) for sign in (1, -1)]
            pieces += [(j, 0, 4, sign, Q(-3 * sign), Q(-3 * sign), 0) for sign in (1, -1)]
        for guard in (1, 2):
            j = guard - 1
            t = int(rng.integers(1, 4))
            a, b, w = (Q(int(x), 4) for x in rng.integers(-9, 10, size=3))
            w = abs(w) + Q(1, 4)
            for s in (-1, 1):
                pieces.append((j, t, t + 1, s, a + s * w, b + s * w, s * guard))
            limit = Q(int(rng.integers(-7, 8)), 4)
            pieces.append((j, 3, 4, (-1) ** j, limit, limit, 0))
        lower, upper = [], []
        for j, u, v, s, a, b, g in pieces:
            slope = (b - a) / (v - u) if v != u else Q(0)
            (lower if s > 0 else upper).append(ca.Atom(j, Q(u), Q(v), slope, a - u * slope, g))
        best, _, cuts = ca.latest_split(2, Q(4), Q(1), lower, upper)
        probes = {Q(0), Q(1), Q(2), Q(3), Q(4)}
        if best is not None:
            probes |= {best, max(Q(0), best - Q(1, 128)), min(Q(4), best + Q(1, 128))}
        for r in probes:
            knots = sorted({Q(i) for i in range(5)} | {r})
            feasible = False
            for signs in itertools.product((-1, 1), repeat=2):
                intervals = [[[-3.0, 3.0] for _ in knots] for _ in range(2)]
                for j, u, v, s, a, b, g in pieces:
                    if g and signs[abs(g) - 1] * g < 0:
                        continue
                    for i, t in enumerate(knots):
                        if u <= t <= v:
                            y = float(a + (b - a) * (t - u) / max(v - u, 1))
                            interval = intervals[j][i]
                            if s > 0:
                                interval[0] = max(interval[0], y)
                            else:
                                interval[1] = min(interval[1], y)
                good = fork_lp(intervals, list(map(float, knots)), float(r))
                by_cuts = not any(
                    c.threshold < r and all(ca.active(g, signs) for g in c.guard) for c in cuts
                )
                check(good == by_cuts, "guarded cap vs two-copy LP")
                feasible |= good
                total += 1
            check(feasible == (best is not None and r <= best), "bottleneck threshold")
            active += int(feasible)
    # Opposite guards, constant clauses, disconnected implications, no recursion.
    check(ca.solve_sides(0, [(0, 0)]) is None, "constant contradiction")
    check(ca.solve_sides(1, [(1, -1)]) is not None, "mutually exclusive activators")
    chain = [(1, 0)] + [(-i, i + 1) for i in range(1, 4000)] + [(-4000, 0)]
    check(ca.solve_sides(4000, chain) is None, "SCC stack depth")
    return dict(instances=25, assignment_lps=total, feasible_split_tests=active, chain=4000)


def packing() -> Row:
    count = 0
    for k, d, ratio, speed in itertools.product(
        range(1, 9), (0.75, 1.0, 1.4), (0.1, 0.6, 0.85), (0.7, 1.0)
    ):
        w = d * ratio
        s = 2 * math.sqrt((k * d) ** 2 - w * w)
        length = s + 0.1
        answers = [fg.opening(k, w, d, length, speed, 1e3, a) for a in (False, True)]
        for mode, result in enumerate(answers):
            x = np.array(result["positions_m"])
            _, _, z = fg.fit(fg.v_layout(k), x)
            check(abs(x[:, 1]).max() <= w / 2 + 1e-12, "width")
            for i, j in itertools.combinations(range(2 * k + 1), 2):
                check(math.dist(x[i], x[j]) >= d - 1e-12, "all physical pairs")
            check(abs(max((length - x[:, 0]) / speed) - result["duration_s"]) < 1e-10, "tail exit")
            check((np.linalg.norm(z) < 1e-10) == (k == 1 or mode == 1), "nested residual")
            count += 1
        delta = answers[1]["duration_s"] - answers[0]["duration_s"]
        check(abs(delta) < 1e-12 if k == 1 else delta > 0, "strict hull-count separation")
    # Exact rational squares distinguish 7.1, 7.4, and 8.0, independent of float window code.
    a, b = Q(4) * (4 - Q(".6") ** 2), Q(16) * (1 - Q(".6") ** 2)
    check(Q("3.1") ** 2 < b == Q("3.2") ** 2 < Q("3.4") ** 2 < a < 4**2, "opening cuts")
    check(Q("1.7") ** 2 + Q(".6") ** 2 < (2 - 6 * Q(".03287")) ** 2, "strict 32.87 mm")
    windows = []
    for g in (7.1, 7.4, 8.0):
        row = [fg.opening(2, 0.6, 1.0, 4.0, 1.0, g, mode)["entry_s"] for mode in (False, True)]
        check([bool(x) for x in row] == [g >= 7.2, g >= 7.815757], "window label")
        windows.append(row)
    # A single desired entry time cannot fill holes, and zero-width windows are feasible points.
    openings = [(0.0, 7.4), (12.0, 19.2), (25.0, 33.0)]
    intervals = [(lo, hi - 7.2) for lo, hi in openings if hi + 1e-12 >= lo + 7.2]
    check(
        len(intervals) == 3 and intervals[1][1] == 12 and not any(a <= 10 <= b for a, b in intervals),
        "lost holes",
    )
    try:
        fg.opening(2, 0.6, 1.0, 2.0, 1.0, 7.4, True)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid occupancy hypothesis accepted")
    return dict(
        sharp_layouts=count,
        windows=windows,
        disconnected=intervals,
        necessary_per_row_mm=(2 - math.hypot(1.7, 0.6)) * 1000 / 6,
    )


def hidden_and_kinematics() -> Row:
    rng = np.random.default_rng(16437)
    p, obs = fg.pentagon()
    metrics = fg.recovery(p, obs)
    check(
        metrics["closest_pair"] == [2, 3]
        and metrics["map_error"] < 1e-14
        and abs(metrics["minimum_m"] - 0.8988292209540907) < 1e-12,
        "hidden error",
    )
    check(abs(metrics["residual_rms_m"] - 0.3) < 1e-12 and not metrics["peer_floor_ok"], "no recovery")
    for n in (3, 5):
        for p in (fg.v_layout((n - 1) // 2), bench.gate_layout(n)):
            x = rng.normal(size=(n, 2))
            c, mat, z = fg.fit(p, x)
            B = np.column_stack((p, np.ones(n)))
            check(
                np.linalg.norm(B.T @ z) < 1e-12 and np.allclose(c + p @ mat.T + z, x), "orthogonality"
            )
            check((np.linalg.norm(z) < 1e-12) == (n == 3), "rank restriction")
            for order in itertools.permutations(range(n)):
                key = np.array(order)
                c1, mat1, z1 = fg.fit(p[key], x[key])
                check(
                    np.allclose(c, c1)
                    and np.allclose(mat, mat1)
                    and np.allclose(z[key], z1)
                    and fg.closest(x)[0] == fg.closest(x[key])[0],
                    "label permutation",
                )
            # Check rotating shear, station acceleration and a non-affine second derivative.
            J = np.array([[0.0, -1.0], [1.0, 0.0]])

            def jets(t: float) -> tuple[fg.Array, fg.Array, fg.Array]:
                theta, omega = t * t / 2, t
                c, s = math.cos(theta), math.sin(theta)
                r = np.array([[c, -s], [s, c]])
                a = np.array([[1 + t * t, -0.2 * t], [0, 1 - 0.3 * t * t]])
                da = np.array([[2 * t, -0.2], [0, -0.6 * t]])
                dda = np.diag([2.0, -0.6])
                x = p @ (r @ a).T + [t * t, t] + z * t**3
                v = p @ (r @ (da + omega * J @ a)).T + [2 * t, 1.0] + 3 * z * t * t
                acc = (
                    p @ (r @ (dda + 2 * omega * J @ da + J @ a - omega**2 * a)).T
                    + [2.0, 0.0]
                    + 6 * z * t
                )
                return x, v, acc

            dt = 1e-5
            for t in (0.1, 0.5, 1.0):
                jp, jm = jets(t + dt), jets(t - dt)
                for j in (0, 1):
                    check(
                        np.max(abs((jp[j] - jm[j]) / (2 * dt) - jets(t)[j + 1])) < 1e-8,
                        "rotating and residual jets",
                    )
    return metrics


def tangency_and_smoothing() -> Row:
    # Two geometry regimes from the historical finite-passage register, with E=.20, rho=.30.
    e, d, j = 0.581, 1.45, 2 * 0.381 + 0.48 + 0.20 + 0.30
    regimes = []
    for width, length in ((6.5, 14.0), (7.0, 9.0)):
        f, k = width / 2 - e, length / 2 - e
        w = min(fg.D0, f - j)
        tri = (
            f >= math.sqrt(3) * d / 2 + math.sqrt(j * j - d * d / 4) and k >= j + math.sqrt(3) * d / 2
        )
        shear = k >= j + math.sqrt(fg.D0**2 - w * w) + math.sqrt(fg.D0**2 - w * w / 4)
        b = math.sqrt(fg.D0**2 - w * w) / 2
        x = b + math.hypot(1.875, b)
        altitude = w * x / math.hypot(x + b, w / 2)
        regimes.append([tri, shear and altitude > 0.4 and w >= 0.9])
    check(regimes == [[False, True], [True, False]], "length reversal")
    rows = files("spacing_check/labels.csv")
    row = next(r for r in rows if r["seed"] == "116535015")
    a = 0.575 + float(row["traffic_mps"])
    s0, offset, sep = map(float, (row["station_m"], row["offset_m"], row["spacing_m"]))
    options = [
        r
        for r in files("sequence/options.csv")
        if r["seed"] == row["seed"]
        and r["method"] == "G1"
        and r["speed_mps"] == "0.575"
        and r["feasible"] == "1"
    ]
    check(
        len(options) == 2 and all((r["side_1"], r["side_2"]) == ("1", "-1") for r in options),
        "rate-only counterexample",
    )
    obstructions = []
    for angle, u, t, w, p, z, (i, k, l) in (
        (-30, 54.436, 66.388, 67.048, -0.118, 0, (2, 1, 0)),
        (30, 53.531, 65.443, 66.513, -0.146, 0.045, (2, 0, 2)),
    ):
        phi = np.deg2rad(angle + np.arange(3) * 120.0)
        x, y = 1.25 * np.cos(phi), 1.25 * np.sin(phi)
        lower = offset - y[i] + math.sqrt(1.477**2 - (4 + a * u + x[i] - s0) ** 2)
        upper = -offset - y[k] - math.sqrt(1.477**2 - (4 + a * t + x[k] - s0 - sep) ** 2)
        dx = max(0.0, min(5.0, abs(4 + 0.575 * w + x[l] + z - 45) - 2))
        wall = -(4 - 0.3 * (1 + math.cos(math.pi * dx / 5))) + math.sqrt(0.561**2 - z * z) - y[l]

        def loss(h: float, v: float) -> float:
            return -0.32 * h + ((0.32 + v) ** 2 - max(0.0, 0.32 + v - 0.18 * h) ** 2) / 0.36

        obstructions.append(1000 * (min(lower + loss(t - u, p), wall + loss(w - t, -p)) - upper))
    check(27.79 < obstructions[0] < 27.8 and 5.23 < obstructions[1] < 5.24, "acceleration cuts")
    # At isolated |dx|=J no nonempty forbidden interval exists. Reentry permits fresh signs.
    times = np.linspace(-2.0, 2.0, 4001)
    mask = np.abs(2 * times**2 - 2) < 1.0
    check(sum(mask & ~np.r_[False, mask[:-1]]) == 2, "disjoint longitudinal overlaps")
    check(not (abs(1.0) < 1.0), "closed design equality")
    return dict(finite_length_cases=regimes, seed=116535015, acceleration_deficits_mm=obstructions)


def switch_and_archives() -> Row:
    """Independent sign exhaustion, motion checks and rate-stratified historical evidence."""
    z = bench.load().known
    p = fg.fold()
    for mirror in (1, -1):
        pair = fg.PairTracks(z.start, mirror * z.offset, z.speed, z.separation)
        sol = fg.switch(pair, True)
        signs = [mirror] * 3 + [-mirror] * 3
        check(
            sol["status"] == "constructed" and sol["same_excluded"] and sol["signs"] == signs,
            "full contact switch",
        )
        # Keep only necessary snapshots at each own-hull abeam.
        domains, time, base = [], [], []
        for j in range(2):
            for i in range(3):
                y = pair.offset * (-1) ** j - p[i, 1]
                time.append((pair.start + j * pair.separation - 4 - p[i, 0]) / (0.575 + pair.speed))
                base.append(y)
                domains.append([s for s in (-1, 1) if s * y + 1.477 + max(s * p[:, 1]) <= 4 - 0.561])
        feasible = [
            a
            for a in itertools.product((-1, 1), repeat=6)
            if all(g in dom for g, dom in zip(a, domains))
            and all(
                base[i] + 1.477 <= base[j] - 1.477 + 0.32 * abs(time[i] - time[j])
                for i in range(6)
                for j in range(6)
                if a[i] > 0 > a[j]
            )
        ]
        check(feasible == [tuple(signs)], "unique signs without solver")
        t = np.linspace(0.0, 82 / 0.575, 100001)
        b = np.zeros_like(t)
        bounds = np.r_[0.0, np.ravel(sol["overlap_s"]), t[-1]]
        for j, displacement in enumerate(np.diff([0.0, *sol["height_m"], 0.0])):
            h = bounds[2 * j + 1] - bounds[2 * j]
            dt = np.clip(t - bounds[2 * j], 0.0, h)
            ramp = sol["ramp_s"][j]
            b += (
                0.09
                * np.sign(displacement)
                * (dt**2 - np.maximum(0.0, dt - ramp) ** 2 - np.maximum(0.0, dt - h + ramp) ** 2)
            )
        xf, yf = (4 + 0.575 * t[:, None] + p[:, 0]), b[:, None] + p[:, 1]
        check(
            abs(b[-1]) < 1e-10 and np.abs(np.diff(b) / np.diff(t)).max() <= 0.32, "switch continuity"
        )
        check(
            np.abs(yf).max() <= 3.4 - 0.561 and xf.min() > 0.561 and xf.max() < 90 - 0.561,
            "all eroded supports",
        )
        for j in range(2):
            xo = pair.start + pair.separation * j - pair.speed * t[:, None]
            yo = (-1) ** j * pair.offset
            check(np.hypot(xf - xo, yf - yo).min() > 1.4869, "entire switch contact check")
    sol = fg.switch(z, True)
    fixed = [
        r for r in files("sequence/best.csv") if r["speed_mps"] == "0.575" and r["method"] == "tangent"
    ]
    group = {r["seed"] for r in fixed if r["same"] == "0" and r["change"] == "1"}
    check(len(fixed) == 1920 and len(group) == 194, "conditional cohort")
    t8 = files("arrival_summary/t8.csv")
    logs = files("arrival_factorial/episodes.csv")
    pairs = files("arrival_factorial/pairs.csv")
    rates = {}
    refused: set[str] = set()
    for hz in ("200", "400"):
        panel = [r for r in t8 if r["hz"] == hz]
        check(len(panel) == len({r["seed"] for r in panel}) == 1920, "T8 panel")
        adverse = [r for r in panel if r["Q_collision"] == "1"]
        both = [r for r in panel if r["seed"] in group]
        check(
            len(both) == 194
            and len(adverse) == 726
            and sum(int(r["Q_contract_ok"]) for r in adverse) == 700
            and all(int(r["Q_post_refusal_collision"]) for r in adverse),
            "T8 diagnostic failure",
        )
        count = {
            col: sum(int(r[col]) for r in both)
            for col in (
                "Q_collision",
                "Q_margin_complete",
                "Q_contract_ok",
                "P_collision",
                "P_margin_complete",
            )
        }
        check(list(count.values()) == [194, 0, 186, 117, 64], "T8 mandatory group")
        exact = [r for r in logs if r["hz"] == hz and r["future"] == "both"]
        original = {r["seed"]: r for r in exact if r["arm"] == "raw6"}
        axis = {r["seed"]: r for r in exact if r["arm"] == "axis"}
        refused = {key for key, x in original.items() if x["issued"] == "0"}
        check(len(original) == 960 and len(refused) == 111 and set(axis) == refused, "refusal match")
        check(
            all(
                axis[s]["collision"] == "1"
                and original[s]["collision"] == "0"
                and original[s]["aborted"] == "1"
                and original[s]["margin_complete"] == "0"
                and axis[s]["packets_sha256"] == original[s]["packets_sha256"]
                for s in refused
            ),
            "matched hold outcomes",
        )
        hits = [float(r["impact_s"]) for r in axis.values()]
        check(np.allclose([min(hits), max(hits)], [67.710, 89.135]), "first impact time")
        paired = [
            r
            for r in pairs
            if r["hz"] == hz and r["future"] == "both" and (r["left"], r["right"]) == ("raw6", "axis6")
        ]
        check(len(paired) == 960 and set(original) == {r["seed"] for r in paired}, "unfiltered pairs")
        metrics = {
            key: float(np.mean([float(r[key]) for r in paired]))
            for key in paired[0]
            if key.startswith("prefix")
        }
        check(
            metrics["prefix_survival_left"] == 1 and metrics["prefix_survival_right"] == 849 / 960,
            "prefix survival",
        )
        rates[hz] = dict(
            T8_1920_Q_impacts=726,
            diagnostic_among_impacts=700,
            selected_194=count,
            factorial_960=metrics,
            refusal_count=len(refused),
            centre_impacts=len(hits),
            bank_impacts=0,
            impact_range_s=[min(hits), max(hits)],
            example_centre_s=float(axis["129147389"]["impact_s"]),
        )
    lookup = {r["seed"]: i for i, r in enumerate(files("arrival_lock/prefixes.csv"))}
    x = np.load(DATA / "arrival_lock/packets.npy", mmap_mode="r")
    plans = [
        r for r in files("arrival_factorial/plans.csv") if r["arm"] == "raw6" and r["seed"] in refused
    ]
    check(len(plans) == 111 and lookup["129147389"] == 35, "raw refusal IDs")
    protected = []
    for row in plans:
        computed = fg.refuge(x[lookup[row["seed"]]])
        good = computed["status"] == "protected_reference"
        check(good == (row["static_full"] == "1"), "hold eligibility from delivered prefix")
        if good:
            check(int(row["hold_side"]) == computed["side"], "hold sign")
            protected.append(int(row["seed"]))
    check(len(protected) == 8, "survival vs full static margin")
    return dict(
        signs=sol["signs"],
        minimum_necessary_wrong_side_deficit_m=min(
            row["deficit_m"] for row in sol["reasons"] if row["pair"][1] == 0
        ),
        peak_lateral_mps=max(sol["peak_mps"]),
        archived=rates,
        full_static_seeds=protected,
    )


def rejects(action: Callable[[], Any], label: str) -> None:
    try:
        action()
    except ValueError:
        return
    raise AssertionError(label)


def deadlines_and_reuse() -> Row:
    """Boundary, strict witness, non-nesting, reception age and support expiry."""
    lo = ca.Atom(0, Q(1), Q(3), Q(0), Q(1))
    for world in (0, 1):
        hi = ca.Atom.point(world, 2, Q(1, 4))
        cut = ca.pair_threshold(lo, hi, Q(1))
        check(cut is not None, "missing deadline clause")
        for r in (Q(5, 4) + Q(1, 10**15), Q(8, 5), Q(5, 2)):
            a, b = cut.witness(r)
            d = abs(a - b) if not world else max(abs(a - b), a + b - 2 * r)
            check(1 <= a <= 3 and b == 2 and lo.value(a) - hi.value(b) > d, "strict time pair")
    packets = bench.load().fixes
    good = fg.refuge(packets)
    check(
        good["status"] == "protected_reference"
        and good["side"] == 1
        and good["bank_reserve_m"] > 0.007
        and good["signed_traffic_reserve_m"] > 0.007,
        "bank hold",
    )
    check(fg.refuge(packets, 239.999)["status"] == "unresolved", "expired refuge")
    rejects(lambda: fg.refuge(packets, 241.0, 241.0), "unjustified extension")
    rejects(lambda: fg.refuge(packets[:-10]), "stale at cutoff")
    stale = packets.copy()
    stale[-1, 0] += 0.01
    rejects(lambda: fg.refuge(stale), "future receipt")
    stale[-1, 0], stale[-1, 1] = 18.0, 18.01
    rejects(lambda: fg.refuge(stale), "negative age")
    dup = np.vstack([packets, packets[-1]])
    check(fg.refuge(dup) == good, "duplicates must have no effect")
    dup[-1, 3] += 0.1
    rejects(lambda: fg.refuge(dup), "changed duplicate")
    # Independently check distance to the entire rectangular tube via piecewise quadratic minima.
    env = fg.forecast(packets)
    slots = fg.fold() + [good["station_m"], good["offset_m"]]
    best = math.inf
    for point in slots:
        for m in range(env.shape[2]):
            breaks = {40.0, 240.0}
            for c, j in itertools.product(range(2), repeat=2):
                p, v = env[c, :, m, j]
                if v:
                    breaks.add(float(np.clip((point[j] - p) / v, 40.0, 240.0)))
            knots = sorted(breaks)
            for a, b in zip(knots, knots[1:]):
                mid = env[:, 0, m] + (a + b) / 2 * env[:, 1, m]
                c = np.zeros(2)
                v = np.zeros(2)
                for j in range(2):
                    if mid[0, j] <= point[j] <= mid[1, j]:
                        continue
                    s = int(mid[1, j] < point[j])
                    c[j], v[j] = env[s, :, m, j]
                    c[j] -= point[j]
                t = np.clip(-c @ v / max(v @ v, 1e-30), a, b)
                best = min(best, float(np.linalg.norm(c + t * v)))
    check(best > 1.429, "direct rectangle-distance minimum")
    # Same nominal point, new history set wider by 5 cm on the critical side. Recheck, do not reuse.
    changed = packets.copy()
    changed[:, [3, 7]] += 0.05
    next_env = fg.forecast(changed)

    def contained(new: fg.Array, old: fg.Array) -> bool:
        for t in (40.0, 240.0):  # affine support, so endpoints suffice
            l, h = new[:, 0] + t * new[:, 1]
            a, b = old[:, 0] + t * old[:, 1]
            if (l < a).any() or (h > b).any():
                return False
        return True

    check(
        contained(fg.forecast(packets, lag=5.0), env) and not contained(next_env, env),
        "history support containment",
    )
    moved = fg.refuge(changed)
    check(
        moved["status"] != "protected_reference" or moved["side"] != good["side"],
        "must not silently retain uncovered hold",
    )
    return dict(
        target_m=float(good["offset_m"]),
        min_rectangle_distance_m=best,
        reserve_m=best - 1.422,
        recheck_status=moved["status"],
        recheck_side=moved.get("side"),
        expiry_s=240.0,
        expired_status="unresolved",
    )


def propulsion() -> Row:
    """Independent numerical oracles for the continuous equations and discrete hard drive."""
    n = np.arange(-400, 401)
    effort = n / 400.0
    expected = np.array(
        [0.0 if abs(i) <= 25 else (26.0 if i > 0 else -16.0) * (abs(i) - 25) / 375 for i in n]
    )
    check(np.allclose(dyn.drive(effort), expected, atol=1.0e-14, rtol=0.0), "all PWM codes")
    check(
        np.allclose(dyn.drive(dyn.inverse(expected)), expected, atol=1.0e-14), "nonzero drive inverse"
    )
    check(
        np.allclose(
            dyn.generalized(np.array([[-16.0, 26.0], [26.0, -16.0]])), [[10.0, 5.88], [10.0, -5.88]]
        ),
        "port sign and coupled allocation",
    )
    check(np.allclose(dyn.drive(np.array([-4.0, 4.0])), [-16.0, 26.0]), "clipping")
    check(
        np.allclose(dyn.drive(np.array([24.5, 25.5, 26.5]) / 400.0), [0.0, 26 / 375.0, 26 / 375.0]),
        "nearest even",
    )
    check(np.allclose(dyn.mix(np.array([[80.0, 0.0]]), np.zeros(1)), [[0.012, 0.012]]), "common slew")
    rng = np.random.default_rng(4361)
    ntest = 128
    state = rng.uniform(-0.5, 0.5, (ntest, 8))
    f = rng.uniform(-3.0, 3.0, (ntest, 2))
    rhs = dyn.rhs(state, f)
    u, v, r, tu, tr = state[:, 3:].T
    balance = (
        7.2 * u * rhs[:, 3]
        + 12 * v * rhs[:, 4]
        + 0.88 * r * rhs[:, 5]
        - u * tu
        - r * tr
        + (4.2 + 6.8 * abs(u)) * u * u
        + (14 + 24 * abs(v)) * v * v
        + (1.65 + 2.2 * abs(r)) * r * r
    )
    check(abs(balance).max() < 4e-15, "Coriolis skew and dissipative drag")
    obs = np.asarray(dyn.transition()(state.T, f.T)).T
    check(abs(obs - dyn.rk4(state, f)).max() < 2.0e-15, "symbolic vs vectorized RK4")
    c = dyn.ca
    z = c.SX.sym("z", 10)
    jac = c.Function("sensitivity", [z], [c.jacobian(dyn.transition()(z[:8], z[8:]), z)])
    baseline = np.r_[state[0], f[0]]

    def step(x: fg.Array) -> fg.Array:
        return dyn.rk4(x[:8][None], x[8:][None])[0]

    basis = np.eye(10) * 1e-6
    fd = np.column_stack([(step(baseline + e) - step(baseline - e)) / 2.0e-6 for e in basis])
    err = float(abs(fd - np.asarray(jac(baseline))).max())
    check(err < 5e-9, "RK4 gradients")
    # Neutral water-relative translation with nonzero acceleration and yaw. No double rotation.
    flow = np.array([[1.0, 3.0, np.pi / 2, 0.1, -0.2, 0.4, 0.0, 0.0]])
    move = dyn.rhs(flow, np.zeros((1, 2)), (0.2, 0.1), (0.3, -0.6))
    check(np.allclose(move[0, :5], [0.2, 0.1, 0.4, -0.18, -0.19]), "current derivative and rotation")
    rel = np.array([[[[-1.0, 0.0]], [[1.0, 0.0]]]])
    check(dyn.swept(rel).item() == 0.0 and np.linalg.norm(rel, axis=-1).min() == 1.0, "interior chord")
    # The maximum A*h²/8 is attained by a scalar constant-acceleration parabola.
    for h, a in itertools.product((0.02, 0.1, 0.2, 1.0), (0.18, 1.0, 4.0)):
        tt = np.linspace(0.0, h, 101)
        check(math.isclose(float(max(0.5 * a * tt * (h - tt))), a * h * h / 8), "chord cap")
    for nship, m, k in itertools.product(range(1, 21), range(6), range(12)):
        count = len(list(itertools.combinations(range(nship), 2))) + nship * m
        check(
            count == nship * (nship - 1) // 2 + nship * m and 4 * (k * nship) <= (k + nship) ** 2,
            "complexity",
        )
    return dict(
        pwm_codes=len(n),
        states=ntest,
        jacobian_max_abs=err,
        energy_residual=float(abs(balance).max()),
        combinatorial_cases=20 * 6 * 12,
    )


def verify_tape(tape: cr.Tape) -> str:
    """Replay the entire actuator and state tape independently, including any partial last tick."""
    sha = hashlib.sha256()
    for a in (
        tape.trim_history,
        tape.velocity,
        tape.dispatch,
        tape.accepted_speed,
        tape.raw,
        tape.correction,
        tape.applied,
        tape.issued,
        tape.state,
    ):
        check(np.isfinite(a).all(), "finite tape")
        sha.update(np.asarray(a, dtype="<f8").tobytes())
    check(
        np.array_equal(tape.applied, np.clip(tape.raw + tape.correction, -1.0, 1.0)),
        "pre-saturation log",
    )
    check(np.array_equal(tape.issued, dyn.generalized(dyn.drive(tape.applied))), "exact issued")
    check(
        not np.shares_memory(tape.correction, tape.applied) and not tape.correction.any(), "no shield"
    )
    check(len(tape.issued) + 1 == len(tape.state), "impact endpoints")
    common = np.r_[tape.trim_history.mean(2), tape.raw.mean(2)]
    check(
        abs(np.diff(common, axis=0)).max() <= 0.012 + 1.0e-12 and abs(common).max() <= 0.75 + 1.0e-12,
        "50 Hz common effort",
    )
    post = dyn.rk4(tape.state[:-1].reshape(-1, 8), tape.issued.reshape(-1, 2))
    check(
        np.allclose(post, tape.state[1:].reshape(-1, 8), rtol=0.0, atol=1e-13), "independent RK4 tape"
    )
    return sha.hexdigest()


def clock_and_gate() -> Row:
    """5 Hz decisions, refreshed at 10 Hz, monitored at 50 Hz. No physical firmware assertions."""
    path = HERE.parent / "engineering/unified_interface_spec.md"
    digest = bench.sha(path)
    check(
        digest == "1d275e84af037ea3963d6e8f8fe7fb5e773b0c59f5907238645fe04bb0302c70",
        "v1 schema changed, review the integration",
    )
    code = "\n".join(re.findall(r"```python\n(.*?)\n```", path.read_text(), flags=re.S))
    fields = {
        node.name: [v.target.id for v in node.body if isinstance(v, ast.AnnAssign)]
        for node in ast.parse(code).body
        if isinstance(node, ast.ClassDef)
    }
    check(
        fields["FormationCommand"]
        == ["decision_index", "member_ids", "velocity_en_mps", "request_stop"]
        and fields["SensorObservation"]
        == ["schema", "decision_index", "at_ns", "members", "traffic", "traffic_coverage"],
        "interface boundary",
    )
    fence = np.array([[0.0, -4.0], [24.5, 4.0]])
    cmd = cr.dispatch(
        np.array([[3.75, 0.0], [24.45, 0.0]]), np.array([[0.30, 0.40], [1.0, 0.0]]), fence
    )
    check(np.allclose(cmd, [[4.2, 0.60, 0.50], [24.45, 0.0, 0.0]]), "waypoint fixture")
    check(
        np.allclose(cr.dispatch(np.array([[0.0, 0.0]]), np.array([[0.01, 0.0]]), fence), 0.0), "idle"
    )
    result: Row = dict(schema_sha256=digest)
    for n in (3, 5):
        p = bench.gate_layout(n)
        star = bench.fork("II", Q(12), Q(8, 25), Q(1))
        check(star["upper_s"] == 8.875, "all-label necessary deadline")
        early = bench.gate_action(n, 4.9, star)
        late = bench.gate_action(n, 9.1, star)
        check(bench.gate_action(n, 8.8, star)["action"] == "unresolved", "outer/inner gap")
        check(early["action"] == "pass" and late["action"] == "defer", "online recommendation")
        a = cr.gate_replay(p, early["common_until_s"], {240: 1.0})
        b = cr.gate_replay(p, early["common_until_s"], {240: -1.0})
        wait = cr.gate_replay(p, None, {450: 1.0})
        check(
            np.array_equal(a.state[:246], b.state[:246])
            and np.array_equal(a.velocity[:24], b.velocity[:24])
            and np.array_equal(a.dispatch[:48], b.dispatch[:48])
            and np.array_equal(a.issued[:245], b.issued[:245]),
            "indistinguishable histories",
        )
        check(
            a.velocity[24, 0, 1] > 0 > b.velocity[24, 0, 1]
            and a.issued[245, 0, 1] > 0 > b.issued[245, 0, 1],
            "causal split in commands",
        )
        check(
            np.allclose(a.velocity[0], early["first_velocity_mps"])
            and np.allclose(wait.velocity[0], late["first_velocity_mps"]),
            "actual first proposals",
        )
        check(
            np.array_equal(a.issued[:15], wait.issued[:15])
            and a.issued[15, 0, 0] > wait.issued[15, 0, 0],
            "speed gate delays brake",
        )
        check(wait.accepted_speed[5, 0] == 0.7 and wait.accepted_speed[15, 0] < 0.63, "speed cache")
        rejects(lambda: cr.gate_replay(p, 4.9, {250: 1.0}), "missing distinguishing report")
        cases: Row = {}
        for key, tape, sign in (("A", a, 1), ("B", b, -1), ("late", wait, 0)):
            h = 4.9 if sign else None
            time = np.arange(len(tape.state)) / 50
            ref = cr.gate_reference(time, p, h, sign)
            score = cr.diagnostics(tape, ref, 0.0)
            score["sha256"] = verify_tape(tape)
            check(
                score["ticks"] == 1500
                and score["last_two_s_rest"]
                and score["peer_m"] > 1.41
                and not score["impact"]
                and score["max_yaw_radps"] < math.pi / 4,
                "30 s observation",
            )
            if sign:
                gate = tape.state[600:651]
                check(
                    gate[:, :, 0].min() >= 12
                    and gate[:, :, 0].max() <= 20
                    and (sign * gate[:, :, 1]).min() > 1.0,
                    "physical gate predicate",
                )
                score["gate_min_m"] = float((sign * gate[:, :, 1]).min() - 1.0)
                tail = np.flatnonzero(tape.state[:, :, 0].min(1) >= 20.0)
                check(bool(len(tail)) and tail[0] <= 23 * 50, "tail cleared")
                score["tail_exit_by_s"] = float(tail[0] / 50)
                check(
                    np.linalg.norm(tape.state[-101:, :, :2] - ref[-101:], axis=-1).max() <= 0.18,
                    "simultaneous labelled rest",
                )
            else:
                score["upstream_reserve_m"] = float(12.0 - tape.state[:, :, 0].max())
                check(score["upstream_reserve_m"] > 0.10, "wait before gate")
            cases[key] = score
        result[f"N{n}"] = dict(
            earliest_effective_s=4.9,
            late_s=9.1,
            centroid_latest_s=8.875,
            first_velocity_mps=[a.velocity[0, 0].tolist(), wait.velocity[0, 0].tolist()],
            first_changed_thrust_s=0.30,
            issued_at_0_30=[a.issued[15, 0].tolist(), wait.issued[15, 0].tolist()],
            split_issued=[a.issued[245, 0].tolist(), b.issued[245, 0].tolist()],
            outcomes=cases,
        )
    first = cr.gate_replay(p, None, {450: 1.0}, True)
    bad = float(first.state[:, :, 0].max() - 12.0)
    check(bad > 0.11, "preserve open-loop coast overshoot counterexample")
    result["coast_control_N5_overshoot_m"] = bad
    return result


def physical_switch_and_refuge() -> Row:
    """Same tracker and clock, separate known-track and delivery-only planning fixtures."""
    data = bench.load()
    z = data.known
    motion = fg.switch(z, True)
    t = np.arange(7501) / 50.0
    contacts = np.stack(
        [
            np.column_stack((z.start + j * z.separation - z.speed * t, z.offset * (-1) ** j + 0 * t))
            for j in (0, 1)
        ],
        axis=1,
    )
    tape = cr.switch_replay(motion, cr.StopMonitor(90.0, 3.4, contacts))
    score = cr.diagnostics(tape, cr.switch_reference(t, motion), 0.0, contacts, (90.0, 3.4))
    score["sha256"] = verify_tape(tape)
    check(
        not score["impact"]
        and score["last_two_s_rest"]
        and score["traffic_clearance_m"] > 0.48
        and score["peak_sampled_error_m"] <= 0.18
        and score["max_yaw_radps"] <= np.pi / 4,
        "known-track switch",
    )
    # Commit only from delivered fixes. Scoring uses a separately loaded realization.
    choice = fg.refuge(data.fixes)
    order = (
        ("bank", choice["offset_m"], False),
        ("axis", 0.0, False),
        ("coast_control", choice["offset_m"], True),
    )
    truth = json.loads((DATA / "arrival_panel/inputs.json").read_text())[35]["both"]["traffic"]
    check(
        len(truth) == 2 and all(w["brake"] == 33.9 for w in truth), "delayed braking only in evaluator"
    )
    t = np.arange(11001) / 50.0
    arrivals = cr.moving_contacts(t + 20.0, truth)
    env = fg.forecast(data.fixes)
    for j, s in enumerate((1, -1)):
        face = env[j, 0] + env[j, 1] * (t + 20.0)[:, None, None]
        check((s * (arrivals - face)).min() >= -1.0e-10, "realized traffic inside assumed support")
    results, positions = {}, {}
    for name, offset, coast in order:
        run = cr.refuge_replay(offset, cr.StopMonitor(38.0, 4.0, arrivals), coast)
        ref = cr.refuge_reference(t[: len(run.state)], offset)
        metrics = cr.diagnostics(run, ref, 20.0, arrivals)
        metrics["sha256"] = verify_tape(run)
        check(metrics["ticks"] == len(run.issued), "first contact stop")
        results[name] = metrics
        positions[name] = run.state[:, :, 0].mean(1)
    bank, axis, bad = (results[name] for name, _, _ in order)
    check(
        not bank["impact"]
        and bank["final_s"] == 240.0
        and bank["last_two_s_rest"]
        and bank["peak_sampled_error_m"] <= 0.18
        and bank["wall_m"] > 0.0
        and bank["peer_m"] > 1.41
        and bank["traffic_clearance_m"] > 0.48,
        "nominal waypoint-bank observation",
    )
    check(
        axis["impact"] and 79.2 < axis["final_s"] < 79.5 and axis["ticks"] % 10,
        "centreline impact, retain partial decision",
    )
    check(bad["peak_sampled_error_m"] > 0.18 and not bad["impact"], "tracking budget counterexample")
    k = axis["ticks"]
    prefix = {name: float(px[k] - px[0]) for name, px in positions.items()}
    return dict(
        known_track_switch=score,
        delayed_braking=results,
        paired_prefix_end_s=axis["final_s"],
        centroid_advance_m=prefix,
        tracking_bound_m=0.18,
    )


def finite_backup() -> Row:
    """Independent full interval replay beyond the benchmark's deliberately short prefix."""
    ship = co.strict_stagger()
    check(
        ship["common_count"] == 104
        and ship["axial_min_mps"] >= 0.997
        and ship["axial_max_mps"] <= 1.0
        and ship["passive_axis_max"] == 0.0,
        "trim interval",
    )
    check(
        ship["station_end_m"] > 4.0
        and ship["min_peer_m"] > 1.0
        and ship["max_y_m"] < 0.30
        and max(ship["exits_by_s"]) == 7.36
        and min(ship["entries_by_s"]) > 0.0,
        "strict physical stagger",
    )
    packets = bench.load().fixes
    archived = json.loads((HERE / "benchmark_results.json").read_text())["decisions"]
    result: Row = dict(quantized_stagger=ship)
    for nmpc in (False, True):
        before = perf_counter()
        full = co.complete_hold(packets, nmpc)
        elapsed = perf_counter() - before
        first = full["integrity"]
        for route in ("III",) if nmpc else ("I", "II"):
            measured = archived[route]["F4_refuge"]["pulse"]["first_issued"]
            check(np.allclose(first["first_issued"], measured), "matched physical prefix")
        check(
            first["expiry_s"] == 240
            and first["ticks"] == 11000
            and first["max_common_change"] <= 0.012000001
            and first["full_step_difference"] < 1e-12,
            "replay continuity and clock",
        )
        for name in ("primary", "brake"):
            run = full[name]
            check(
                run["peak_error_m"] < 0.18
                and run["bank_clearance_m"] > 0.16
                and run["full_tube_hull_clearance_m"] > 0.48
                and run["min_peer_m"] > 1.41
                and run["peak_yaw_rate"] < math.pi / 4
                and run["peak_speed_mps"] < 1.15
                and run["end_two_s_peak_mps"] < 0.06,
                "direct terminal extension",
            )
        failed = co.coarse_failure(packets, nmpc)
        check(
            len(failed) == 2
            and all(
                x["upper_bank_touch"] and 39.4 < x["final_s"] < 39.6 and x["hold_ticks"] < 10
                for x in failed.values()
            ),
            "failed held-input extrapolation",
        )
        result["III" if nmpc else "I_and_II"] = dict(
            verified=full, first_contact_coarse=failed, offline_validation_s=elapsed
        )
    # Deliberately omit the second available track as an adverse information ablation.
    # Neither its forecast nor a script reaches the receiver. The evaluator retains both contacts.
    dropped = fg.refuge(packets[:, :6])
    chosen = fg.refuge(packets)
    check(
        dropped["status"] == "protected_reference" and dropped["offset_m"] < chosen["offset_m"],
        "one-contact-only decision",
    )
    truth = json.loads((DATA / "arrival_panel/inputs.json").read_text())[35]["both"]["traffic"]
    t = np.arange(11001) / 50.0
    encounters = cr.moving_contacts(t + 20.0, truth)
    unsafe = cr.refuge_replay(dropped["offset_m"], cr.StopMonitor(38.0, 4.0, encounters))
    summary = cr.diagnostics(
        unsafe, cr.refuge_reference(t[: len(unsafe.state)], dropped["offset_m"]), 20.0, encounters
    )
    end = summary["ticks"]
    rel = unsafe.state[-2:, :, None, :2] - encounters[end - 1 : end + 1, None]
    gap = dyn.swept(rel.reshape(1, 2, -1, 2))[0, 0].reshape(3, 2)
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    check(
        summary["impact"] and end + 1 == len(unsafe.state) and j == 1 and gap[i, j] <= 0.762,
        "late contact omitted from old hold",
    )
    summary.update(
        sha256=verify_tape(unsafe),
        first_hull=int(i),
        omitted_contact=int(j),
        unsafe_target_m=float(dropped["offset_m"]),
        revised_target_m=float(chosen["offset_m"]),
    )
    result["omitted_second_contact"] = summary
    return result


def orientation_checks() -> Row:
    archived = bench.archived_cruise()
    generated = fg.orientation(40.0)
    check(np.max(abs(archived - generated)) < 1.0e-12, "geometric reconstruction")
    a, b = rigorous_cruise(archived), rigorous_cruise(generated)
    check(a == b, "independent proof of both cubic sequences")
    check(
        not fg.check_cruise(fg.orientation(30.0))["verified"]
        and fg.check_cruise(generated)["verified"],
        "free angle counterexample",
    )
    a.update(max_jet_difference=float(abs(archived - generated).max()), certified_tapes=2)
    return a


def kernel(live: bool) -> Row:
    """Check actual Lean dependencies, or verify the archived run still matches the source text."""
    source = HERE / "Proofs.lean"
    body = source.read_text()
    names = re.findall(r"^theorem\s+(\w+)", body, flags=re.M)
    digest = bench.sha(source)
    check(not re.search(r"\b(sorry|admit|axiom|unsafe)\b", body), "unproved shortcut")
    check(len(names) >= 38 and len(names) == len(set(names)), "theorem inventory")
    if not live:
        prior = json.loads((HERE / "verification_results.json").read_text())["results"]["kernel"]
        check(
            prior["mode"] == "live"
            and prior["source_sha256"] == digest
            and list(prior["uses"]) == names,
            "Lean source changed, run --lean",
        )
        return dict(
            mode="prior live run checked by source digest only",
            source_sha256=digest,
            theorems=len(names),
            prior_version=prior["version"],
        )
    exe = shutil.which("lean")
    if not exe:
        raise RuntimeError("use a Lean 4.19.0 environment with mathlib v4.19.0 for --lean")
    version = subprocess.check_output([exe, "--version"], text=True).strip()
    check("4.19.0" in version, "Lean version")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "Evidence.lean"
        path.write_text(body + "\n" + "\n".join("#print axioms Fleet." + n for n in names) + "\n")
        run = subprocess.run(
            [exe, "-DwarningAsError=true", str(path)],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=180,
        )
    log = run.stdout + run.stderr
    check(run.returncode == 0, "Lean verification failed\n" + log)
    uses: Row = {}
    for n in names:
        match = re.search(
            r"'Fleet\." + n + r"' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",
            log,
        )
        check(match is not None, "axiom report for " + n + "\n" + log[:400])
        values = [v.strip() for v in (match[1] or "").split(",") if v.strip()]
        check(set(values) <= {"propext", "Classical.choice", "Quot.sound"}, "unexpected axiom")
        uses[n] = values
    return dict(
        mode="live",
        version=version,
        mathlib="v4.19.0",
        source_sha256=digest,
        theorems=len(names),
        uses=uses,
        log_sha256=hashlib.sha256(log.encode()).hexdigest(),
    )


def compare_nested(a: Any, b: Any) -> None:
    """Check archived decisions up to optimizer/platform rounding, with matching types for flags."""
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "record fields")
        for key in a:
            compare_nested(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        check(len(a) == len(b), "record shape")
        for x, y in zip(a, b):
            compare_nested(x, y)
    elif isinstance(a, float):
        check(math.isclose(a, b, rel_tol=2.0e-7, abs_tol=1.0e-8), "numeric drift")
    else:
        check(a == b, "decision drift")


def validate_benchmark(table: Row) -> None:
    reps = table["meta"]["repetitions"]
    check(table["meta"]["input_hashes"] == bench.INPUT_HASHES, "input manifest")
    for file, expected in table["meta"]["code_sha256"].items():
        check(bench.sha(HERE / file) == expected, "changed benchmark implementation")
    for r in bench.ROUTES:
        label = table["decisions"][r]
        check(set(label) == set(bench.TASKS), "benchmark sizes")
        rows = table["elapsed_ms"][r]
        for task in bench.TASKS:
            p = label[task]["pulse"]
            check(
                p["valid"]
                and p["shared"]
                and p["min_chord_margin_m"] > 0
                and all(v is None for v in p["bad_tick"])
                and p["max_common_change"] <= 0.01200001,
                "nominal pulse and braking continuation",
            )
            if r == "III":
                check(
                    p["converged"] and p["max_nlp_violation"] <= 1.0e-7 and p["variables"] >= 210,
                    "physical shooting feasibility and size",
                )
            part = table["physical_ms"][r][task]
            check(
                len(rows[task]) == len(part) == reps
                and all(t >= v > 0 for t, v in zip(rows[task], part)),
                "all wall times retained",
            )
        for key in (*bench.TASKS, "N3", "N5", "pooled"):
            values = sorted(
                v
                for name in bench.TASKS
                if key in ("pooled", name, "N" + str(label[name]["pulse"]["hulls"]))
                for v in rows[name]
            )
            stat = table["latency"][r][key]
            check(
                len(values) == stat["n"]
                and max(values) == stat["max_ms"]
                and stat["misses_50ms"] == sum(v >= 50 for v in values),
                "counts and tail",
            )
            for q, field in ((0.50, "median_ms"), (0.95, "p95_ms"), (0.99, "p99_ms")):
                rank = q * (len(values) - 1)
                low, high = values[math.floor(rank)], values[math.ceil(rank)]
                value = low + (high - low) * (rank % 1)
                check(math.isclose(stat[field], value, abs_tol=1e-12), "quantile reconstruction")
        check(
            label["F1"]["action"] == "cruise" and label["F1"]["fixed30_m"] > 0,
            "slowdown false positive",
        )
        check(
            label["F2"]["action"] == "stagger"
            and label["F2"]["affine_status"] == ("unresolved" if r == "III" else "excluded"),
            "local failure is not a family cut",
        )
        for task in ("F3_3", "F3_5"):
            row = label[task]
            check(
                row["action"] == ["pass", "defer"]
                and row["late_deficit_m"] == 1.0
                and row["boundary"]["action"] == "unresolved",
                "causal branch",
            )
            check(
                row["scalar"]["lower_s"] <= 1.0 <= row["scalar"]["upper_s"]
                and row["gate"]["lower_s"] <= 8.875 <= row["gate"]["upper_s"],
                "analytical deadlines",
            )
            check(
                row["continuous_sides"] == dict(south_s=1.0, north_s=1.25, best_s=1.25, side=1),
                "continuous latest report by side",
            )
        check(
            label["F4_switch"]["switch"]["same_excluded"]
            and label["F4_refuge"]["refuge"]["status"] == "protected_reference",
            "T8 decisions",
        )
        check(
            label["F5"]["action"] == "deny recovery" and label["F5"]["valid_control"]["peer_floor_ok"],
            "hidden residual",
        )


def timing(reps: int) -> Row:
    archive = HERE / "benchmark_results.json"
    reference = json.loads(archive.read_text())
    validate_benchmark(reference)
    check(reference["meta"]["repetitions"] >= 101, "registered repetition floor")
    repeat_path = HERE / "benchmark_repeat.json"
    repeat = json.loads(repeat_path.read_text())
    measured = repeat["measurement"]
    check(
        repeat["code_sha256"] == reference["meta"]["code_sha256"]
        and measured["archived_sha256"] == bench.sha(archive),
        "repeat provenance",
    )
    for r in bench.ROUTES:
        rows = measured["live_samples_ms"][r]
        for key in (*bench.TASKS, "N3", "N5", "pooled"):
            values = [
                v
                for q, xs in rows.items()
                if key in ("pooled", q, "N" + str(reference["decisions"][r][q]["pulse"]["hulls"]))
                for v in xs
            ]
            compare_nested(bench.summary(values), measured["live_latency"][r][key])
    md = (HERE / "algorithm_pseudocode.md").read_text()
    tex = re.findall(r"```latex\n(.*?)\n```", md, flags=re.S)
    check(
        len(tex) == 4 and "\n".join(tex) + "\n" == (HERE / "algorithm_pseudocode.tex").read_text(),
        "stand-alone LaTeX differs from published pseudocode",
    )
    fresh = bench.benchmark(reps, 1)
    validate_benchmark(fresh)
    compare_nested(fresh["decisions"], reference["decisions"])
    return dict(
        archived_sha256=bench.sha(archive),
        repeat_sha256=bench.sha(repeat_path),
        archived_pooled={r: reference["latency"][r]["pooled"] for r in bench.ROUTES},
        live_repetitions=reps,
        warmup=1,
        live_samples_ms=fresh["elapsed_ms"],
        live_latency=fresh["latency"],
        matching_decisions=3 * len(bench.TASKS),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", action="store_true", help="run Lean and inspect the exact axioms")
    parser.add_argument("--repetitions", type=int, default=5, help="fresh repetitions per timed query")
    parser.add_argument("--output", type=Path, help="optional JSON result under the new project")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("at least one fresh trial is required")
    if args.output:
        dst = args.output.resolve()
        if dst == HERE / "verification_results.json" and not args.lean:
            parser.error("a digest-only check cannot replace the live Lean record")
        if dst == HERE / "benchmark_results.json" or dst.suffix != ".json":
            parser.error("choose a separate result JSON")
    tests: list[tuple[str, Callable[[], Row]]] = [
        ("kernel", lambda: kernel(args.lean)),
        ("continuous_cruise", orientation_checks),
        ("cell_exclusion", cell_checks),
        ("tree_and_sides", tree_exhaustion),
        ("report_deadline", deadlines),
        ("continuous_guarded_deadline", weighted_sides),
        ("strip_separation", packing),
        ("labels_and_kinematics", hidden_and_kinematics),
        ("motion_limits", tangency_and_smoothing),
        ("switch_and_archives", switch_and_archives),
        ("refuge_and_expiry", deadlines_and_reuse),
        ("physics_and_counts", propulsion),
        ("causal_command_clock", clock_and_gate),
        ("nominal_switch_and_refuge", physical_switch_and_refuge),
        ("finite_backup", finite_backup),
        ("benchmark", lambda: timing(args.repetitions)),
    ]
    result: Row = {}
    times: Row = {}
    for name, fn in tests:
        begin = perf_counter()
        result[name] = fn()
        times[name] = perf_counter() - begin
        print(f"PASS  {name:<30} {times[name]:7.3f} s", flush=True)
    print("Proof evidence", result["kernel"]["mode"], result["kernel"]["theorems"], "statements")
    print(
        "Fresh pooled P95 ms",
        {
            r: round(result["benchmark"]["live_latency"][r]["pooled"]["p95_ms"], 3)
            for r in bench.ROUTES
        },
    )
    print(f"{len(result)}/{len(tests)} groups passed (100%). Development checks only.")
    if args.output:
        logfiles = (
            "sequence/best.csv",
            "sequence/options.csv",
            "arrival_summary/t8.csv",
            "arrival_factorial/episodes.csv",
            "arrival_factorial/pairs.csv",
            "arrival_factorial/plans.csv",
            "arrival_lock/prefixes.csv",
            "arrival_panel/inputs.json",
        )
        bench.save(
            args.output,
            dict(
                passed=len(result),
                total=len(tests),
                python=sys.version.split()[0],
                scipy=scipy.__version__,
                results=result,
                elapsed_s=times,
                source_sha256={p.name: bench.sha(p) for p in sorted(HERE.glob("*.py"))},
                audit_sha256={p: bench.sha(DATA / p) for p in logfiles},
            ),
        )


if __name__ == "__main__":
    main()
