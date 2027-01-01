#!/usr/bin/env python3
"""Three Phase 2 development prototypes, full labels and causal input boundaries.

Run from any working directory with the workspace Python. No writes unless
--output is supplied. Input loading, validation and graph setup are separate
from warmed wall times. This is not a field deadline or a mission success study.
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import casadi
import numpy as np
import scipy
from scipy.optimize import linprog, minimize

from causal import Atom, Bound, latest_split, metric, select
import fleet_geometry as fg
import shooting as dyn

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "oe_v65" / "results"
ROUTES = ("I", "II", "III")
TASKS = ("F1", "F2", "F3_3", "F3_5", "F4_switch", "F4_refuge", "F5")
INPUT_HASHES = {
    "orientation_check/knots.csv": "2fab22ebe135274a6329519e3952ef85734456731c1fc6eba3911efba8c36818",
    "arrival_lock/packets.npy": "0ecca3dc281d22934f1ff670e01bec7dc7109e208023cbb9039a45db086180da",
    "spacing_check/labels.csv": "1cffb83c3d94bf2acff40fed948551ae40f790cebf22af9424278b44410e0b30",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Inputs:
    """Only raw delivered fixes [181,10] and a declared track pair."""

    fixes: fg.Array
    known: fg.PairTracks


def archived_cruise() -> fg.Array:
    """Independent oracle for verification only. No prototype receives these archived knots."""
    data = np.loadtxt(ARCHIVE / "orientation_check/knots.csv", delimiter=",", skiprows=1)
    if not np.array_equal(data[:, :2], np.indices((1334, 3)).reshape(2, -1).T):
        raise ValueError("invalid physical label order")
    return data[:, 2:].reshape(-1, 3, 4)


def load() -> Inputs:
    """The orchestrator reads archived records. It discards truth labels and outcomes."""
    for filename, expected in INPUT_HASHES.items():
        if sha(ARCHIVE / filename) != expected:
            raise ValueError(f"fixture changed: {filename}")
    # First refusal with a full recorded static margin. No hold sign or truth enters.
    fixes = np.load(ARCHIVE / "arrival_lock/packets.npy", mmap_mode="r", allow_pickle=False)[35].copy()
    with (ARCHIVE / "spacing_check/labels.csv").open() as stream:
        row = next(v for v in csv.DictReader(stream) if v["seed"] == "116015017")
        known = fg.PairTracks(
            *(float(row[k]) for k in ("station_m", "offset_m", "traffic_mps", "spacing_m"))
        )
    fixes.setflags(write=False)
    return Inputs(fixes, known)


def optimize_layout(affine: bool) -> dict[str, Any]:
    """Direct competitor, free preformed slots with one fixed station order. Local only."""
    j = np.arange(-2, 3)
    y = 0.14 * abs(j) - 0.14 if affine else 0.28 * (-1.0) ** j
    x0 = np.r_[1.03 * j, y]
    i, l = np.triu_indices(5, 1)

    def feasible(z: fg.Array) -> fg.Array:
        x, b = z[:5], z[5:]
        return np.r_[np.diff(x), (x[i] - x[l]) ** 2 + (b[i] - b[l]) ** 2 - 1]

    def equalities(z: fg.Array) -> fg.Array:
        if not affine:
            return z[2:3]
        return np.r_[z[2], z[[0, 2, 5, 7]] - 2 * z[[1, 3, 6, 8]] + z[[2, 4, 7, 9]]]

    res = minimize(
        lambda z: z[4] - z[0],
        x0,
        method="SLSQP",
        bounds=[(-5.0, 5.0)] * 5 + [(-0.3, 0.3)] * 5,
        constraints=[dict(type="ineq", fun=feasible), dict(type="eq", fun=equalities)],
        options=dict(ftol=1e-11, maxiter=100),
    )
    layout = np.column_stack((res.x[:5], res.x[5:]))
    good = res.success and min(feasible(res.x)) > -1e-8 and max(abs(equalities(res.x))) < 1e-8
    return dict(
        converged=bool(good),
        duration_s=float(4 + res.fun),
        min_peer_m=fg.closest(layout)[0],
        accepted_7_4=bool(good and 4 + res.fun <= 7.4),
        family_exclusion=False,
    )


def fork(route: str, t: Q, rate: Q, displacement: Q) -> dict[str, Any]:
    """Meet simultaneous opposite gate bounds at t, from b(0)=0. Single common prefix."""
    if route == "I":
        # Intersect a continuous box of reachable prefix states and two backwards cones.
        lo, hi = Q(0), t
        for _ in range(40):
            split = (lo + hi) / 2
            room = rate * (t - split)
            if max(-rate * split, displacement - room) <= min(rate * split, -displacement + room):
                lo = split
            else:
                hi = split
        return dict(lower_s=float(lo), upper_s=float(hi), method="prefix interval bisection")
    if route == "II":
        starts = [Atom.point(w, 0, 0, source="root") for w in (0, 1)]
        star, _, cuts = latest_split(
            0,
            t,
            rate,
            [*starts, Atom.point(0, t, displacement, source="A: lower gate")],
            [*starts, Atom.point(1, t, -displacement, source="B: upper gate")],
        )
        if star is None:
            raise ArithmeticError("fixture infeasible even with immediate information")
        return dict(
            lower_s=float(star),
            upper_s=float(star),
            blocking=[c.sources for c in cuts if c.threshold == star],
            method="critical report and 2-SAT",
        )
    # Scenario terminal subproblem. Decision (split, shared b, terminal b_A, terminal b_B).
    v, end, d = float(rate), float(t), float(displacement)
    sol = linprog(
        [-1.0, 0.0, 0.0, 0.0],
        A_ub=[
            [-v, 1, 0, 0],
            [-v, -1, 0, 0],
            [v, -1, 1, 0],
            [v, 1, -1, 0],
            [v, -1, 0, 1],
            [v, 1, 0, -1],
        ],
        b_ub=[0, 0, v * end, v * end, v * end, v * end],
        bounds=[(0, end), (None, None), (d, None), (None, -d)],
        method="highs",
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    return dict(lower_s=float(sol.x[0]), upper_s=float(sol.x[0]), method="scenario LP (numeric)")


def scalar_replay(r: Q) -> dict[str, Any]:
    """Exact tree support for the two-world scalar falsifier, 0 < r < 2."""
    d = metric((0, 0, 1, 1), (Q(0), r, Q(2), Q(2)))
    sol = select(0, d, Q(1), [Bound(0, 0), Bound(2, 1, 0, "A")], [Bound(0, 0), Bound(3, -1, 0, "B")])
    return dict(
        effective_s=float(r),
        path_m=None if sol.path is None else list(map(float, sol.path)),
        deficit_m=float(max((x.deficit for x in sol.conflicts), default=0)),
    )


def split_segment_lp(sign: int, segment: int) -> float:
    """Scenario LP. Common split variable in [segment,segment+1], two linear paths.

    The two paths have knots at 0,1,2,3 and the split itself. For each fixed
    ordering, rate bounds are linear even when the event time is optimized.
    """
    unknown = 11
    ine, eq = [], []
    limits: list[tuple[float | None, float | None]] = [(segment, segment + 1)]
    order = list(range(segment + 1)) + [4] + list(range(segment + 1, 4))
    eye = np.eye(unknown)
    target = -eye[0]
    for world in range(2):
        values = eye[1 + 5 * world : 6 + 5 * world]
        for t in range(5):
            if t == 0:
                limits.append((0.0, 0.0))
            elif world == 0 and (t != 4 or segment >= 1):
                limits.append((1.0, None) if sign > 0 else (None, -1.0))
            elif world == 1 and t == 2:
                limits.append((0.0, 0.25))
            else:
                limits.append((None, None))
        for a, b in zip(order, order[1:]):
            free = int(b == 4) - int(a == 4)
            fixed = (b % 4) - (a % 4)
            for direction in (1.0, -1.0):
                ine.append((direction * (values[b] - values[a]) - free * eye[0], fixed))
    for i in order[: segment + 2]:
        eq.append(eye[i + 1] - eye[i + 6])
    sol = linprog(
        target,
        A_ub=np.array([a for a, _ in ine]),
        b_ub=np.array([b for _, b in ine]),
        A_eq=np.array(eq),
        b_eq=np.zeros(len(eq)),
        bounds=limits,
        method="highs",
    )
    if sol.status not in (0, 2):
        raise ArithmeticError(sol.message)
    return float(sol.x[0]) if sol.success else -1.0


def guarded_fork(route: str) -> dict[str, Any]:
    """A requires one side of (-1,1) over [1,3], B needs [0,.25] at 2. Unit rate."""
    if route == "II":
        root = [Atom.point(world, 0, 0) for world in range(2)]
        lo = [
            *root,
            Atom(0, Q(1), Q(3), Q(0), Q(1), 1, "A north"),
            Atom.point(1, 2, 0, source="B lower"),
        ]
        hi = [
            *root,
            Atom(0, Q(1), Q(3), Q(0), Q(-1), -1, "A south"),
            Atom.point(1, 2, 0.25, source="B upper"),
        ]
        star, assignment, cuts = latest_split(1, Q(3), Q(1), lo, hi)
        if star is None or assignment is None:
            raise ArithmeticError("no side")
        scores = [float(min(c.threshold for c in cuts if set(c.guard) == {0, s})) for s in (-1, 1)]
        best, side = float(star), assignment[0]
    elif route == "I":
        scores = []
        for s in (-1, 1):
            a, b = Q(0), Q(2)
            for _ in range(40):
                r = (a + b) / 2
                forced = min(Q(1), r)
                low, high = max(-r, r - 2), min(r, Q(9, 4) - r)
                if max(low, forced) <= high if s > 0 else low <= min(high, -forced):
                    a = r
                else:
                    b = r
            scores.append(float(a))
        best, side = max(scores), (-1, 1)[int(np.argmax(scores))]
    else:
        scores = [max(split_segment_lp(s, j) for j in range(3)) for s in (-1, 1)]
        best, side = max(scores), (-1, 1)[int(np.argmax(scores))]
    return dict(south_s=scores[0], north_s=scores[1], best_s=best, side=side)


def gate_layout(n: int) -> fg.Array:
    """Staggered finite labels [N,2]. Same construction for three and five."""
    j = np.arange(n)
    y = 0.08 * (-1.0) ** j
    return np.column_stack((1.5 * (j - j.mean()), y - y.mean()))


def gate_action(n: int, effective: float, deadline: dict[str, Any]) -> dict[str, Any]:
    """Online effect of a public information timing guarantee, never a hidden world label.

    At 12..13 s, all passing hulls must occupy the open half of a timed gate.
    A late split forces an upstream brake. For an intermediate split neither the
    rate bound nor this particular rest-to-rest quintic may decide the question.
    """
    p = gate_layout(n)
    travel = 12.0 - effective
    height = 1.12
    if effective > deadline["upper_s"]:
        # Uniform brake .175 m/s^2 over 4 s then occupy the upstream refuge until 30 s.
        target = 7.4 + 0.7 * 4 / 2
        reserve = 12 - target - float(p[:, 0].max())
        if reserve <= 0:
            return dict(action="unresolved")
        return dict(
            action="defer",
            first_velocity_mps=[0.7 - 0.175 * 0.2, 0.0],
            crossing="excluded"
            if deadline["method"] != "scenario LP (numeric)"
            else "numeric conflict",
            refuge_m=target,
            refuge_reserve_m=reserve,
            expiry_s=30.0,
        )
    if travel <= 0 or height * 1.875 / travel > 0.32 or height * 10 / np.sqrt(3) / travel**2 > 0.18:
        return dict(action="unresolved", crossing="outer only")
    y_clear = height - max(abs(p[:, 1])) - 1.0
    x_clear = min(7.4 + 0.7 * 12 + p[:, 0].min() - 12, 20 - (7.4 + 0.7 * 13 + p[:, 0].max()))
    if min(y_clear, x_clear) <= 0 or fg.closest(p)[0] < 1.41:
        return dict(action="unresolved")
    return dict(
        action="pass",
        first_velocity_mps=[0.7, 0.0],
        common_until_s=effective,
        gate_reserve_m=float(min(y_clear, x_clear)),
        tail_exit_s=float((20 - p[:, 0].min() - 7.4) / 0.7),
        recovery_s=21.0,
        stop_s=27.0,
        expiry_s=30.0,
    )


def line(p: fg.Array, velocity: float, origin: float) -> fg.Array:
    """Constant velocity reference [H+1,N,4] for a direct 200 ms hold probe."""
    t = np.arange(dyn.HORIZON + 1) * dyn.DT * dyn.STEPS
    jets = np.zeros((len(t), len(p), 4))
    jets[:, :, :2] = p
    jets[:, :, 0] += origin + t[:, None] * velocity
    jets[:, :, 2] = velocity
    return jets


def gate_probe(n: int) -> dyn.Pulse:
    """Shared .2 s from 4.7 s to the 4.9 s effective split, then the actual two quintics."""
    a = line(gate_layout(n), 0.70, 7.4 + 0.7 * 4.7)
    b = a.copy()
    z = np.maximum(0.0, np.arange(-1, dyn.HORIZON) * dyn.DT * dyn.STEPS) / 7.1
    for jets, sign in ((a, 1.0), (b, -1.0)):
        jets[:, :, 1] += (sign * 1.12 * z**3 * (10 - 15 * z + 6 * z * z))[:, None]
        jets[:, :, 3] += (sign * 1.12 * 30 / 7.1 * z**2 * (1 - z) ** 2)[:, None]
    return dyn.pulse(a, dyn.box(n, 0.0, 30.0, 3.0), np.empty((0, 5)), 1.41, alternate=b)


def short_probe(knots: fg.Array) -> dyn.Pulse:
    """Near the second follower's crossing. An eroded local support for each hull."""
    tick = 607
    j = knots[tick : tick + 2 * dyn.HORIZON + 1 : 2]
    walls = dyn.box(3, fg.ERODE, 76 - fg.ERODE, 4.7 - fg.ERODE)
    # f=min(4.7,max(3.75,3.75+.5*(x-38.55),...)). One valid supporting side per slot.
    slope = np.where(j[0, :, 0] > 39.0, 0.5, 0.0)
    c = 3.75 - 38.55 * slope - fg.ERODE * np.hypot(1.0, slope)
    w = np.stack((-slope, np.ones(3), c), axis=1)
    extra = np.stack((w, w * [1.0, -1.0, 1.0]), axis=1)
    track = np.array([[72 + fg.D0 - fg.U * (tick / 10), 0.0, -fg.U, 0.0, fg.GUARD]])
    return dyn.pulse(j, np.concatenate((walls, extra), axis=1), track, 1.41)


def switch_probe(z: fg.PairTracks, answer: dict[str, Any]) -> dyn.Pulse:
    """Probe the start of the actual switch, with both public constant tracks."""
    p = fg.fold()
    t0 = answer["overlap_s"][0][1]
    h = np.arange(dyn.HORIZON + 1) * dyn.DT * dyn.STEPS
    j = line(p, fg.U, 4 + fg.U * t0)
    sign = answer["signs"][0]
    j[:, :, 1] += answer["height_m"][0] - sign * 0.09 * h[:, None] ** 2
    j[:, :, 3] -= sign * 0.18 * h[:, None]
    tracks = np.array(
        [
            [z.start + k * z.separation - z.speed * t0, z.offset * (-1) ** k, -z.speed, 0.0, fg.GUARD]
            for k in (0, 1)
        ]
    )
    return dyn.pulse(j, dyn.box(len(p), 0.561, 89.439, 3.4 - 0.561), tracks, 1.41)


def refuge_probe(answer: dict[str, Any]) -> dyn.Pulse:
    """At 20 s both arrivals are outside the probe by the independently checked axial bound."""
    j = line(fg.fold(), fg.U, 15.5)
    h = np.arange(dyn.HORIZON + 1) * dyn.DT * dyn.STEPS
    t = h / 20
    j[:, :, 0] -= (fg.U * h * h / 40)[:, None]
    j[:, :, 2] -= (fg.U * t)[:, None]
    j[:, :, 1] += answer["offset_m"] * (t**3 * (10 - 15 * t + 6 * t * t))[:, None]
    j[:, :, 3] += answer["offset_m"] * (1.5 * t * t * (1 - t) ** 2)[:, None]
    return dyn.pulse(j, dyn.box(3, 0.561, 38 - 0.561, 4 - 0.561), np.empty((0, 5)), 1.41)


def decide(route: str, task: str, data: Inputs) -> dict[str, Any]:
    """Run one small query. The same output checks and authority apply on each route."""
    if route not in ROUTES or task not in TASKS:
        raise ValueError("route/task")
    result: dict[str, Any] = {}
    if task == "F1":
        if route != "III":
            result["box"] = fg.throat_partition()
        # All three generate the development candidate and check its full sweep.
        result["fixed30_m"] = float(fg.throat_cut(Q(0), Q(0), Q(0), Q(0)) or 0)
        knots = fg.orientation(40.0)
        result["north40"] = fg.check_cruise(knots)
        result["action"] = "cruise" if result["north40"]["verified"] else "unresolved"
        p = short_probe(knots)
    elif task == "F2":
        if route == "III":
            result["affine"], result["free"] = optimize_layout(True), optimize_layout(False)
            result["affine_status"] = "unresolved"  # A local optimum is not a global certificate.
        else:
            result["affine"], result["free"] = (
                fg.opening(2, 0.6, 1.0, 4.0, 1.0, 7.4, affine) for affine in (True, False)
            )
            result["affine_status"] = "excluded" if not result["affine"]["entry_s"] else "possible"
        labels = np.arange(5)
        # A strict interior witness, distinct from the equality construction at 7.2 s.
        pos = np.column_stack((-0.06 - 0.82 * labels, 0.29 * (-1.0) ** labels))
        result["strict_witness"] = dict(
            minimum_m=fg.closest(pos)[0],
            entry_s=-pos[0, 0],
            exit_s=4.0 - pos[-1, 0],
            width_m=float(np.ptp(pos[:, 1])),
        )
        result["action"] = (
            "stagger"
            if (
                fg.closest(pos)[0] >= 1.0
                and -pos[0, 0] >= 0
                and 4 - pos[-1, 0] <= 7.4
                and abs(pos[:, 1]).max() <= 0.30
            )
            else "unresolved"
        )
        p = dyn.pulse(line(pos, 1.0, 0.0), dyn.box(len(pos), -6.0, 10.0, 0.30), np.empty((0, 5)), 1.0)
    elif task.startswith("F3"):
        n = int(task[-1])
        result["scalar"] = fork(route, Q(2), Q(1), Q(1))
        result["continuous_sides"] = guarded_fork(route)
        result["late_deficit_m"] = scalar_replay(Q(3, 2))["deficit_m"]
        deadline = fork(route, Q(12), Q(8, 25), Q(1))
        result["gate"] = deadline
        result["early"] = gate_action(n, 4.9, deadline)
        result["late"] = gate_action(n, 9.1, deadline)
        result["boundary"] = gate_action(n, 8.8, deadline)
        result["action"] = [result["early"]["action"], result["late"]["action"]]
        p = gate_probe(n)
    elif task == "F4_switch":
        result["switch"] = fg.switch(data.known, route == "II")
        if result["switch"]["status"] != "constructed":
            return dict(action="unresolved", **result)
        result["action"] = "switch"
        p = switch_probe(data.known, result["switch"])
    elif task == "F4_refuge":
        result["refuge"] = fg.refuge(data.fixes)
        if result["refuge"]["status"] != "protected_reference":
            return dict(action="unresolved", **result)
        result["action"] = "refuge"
        p = refuge_probe(result["refuge"])
    else:
        nominal, observed = fg.pentagon()
        result["hidden"] = fg.recovery(nominal, observed)
        result["action"] = "deny recovery" if not result["hidden"]["peer_floor_ok"] else "unresolved"
        # No planner should move the invalid fleet. Cost includes a different, valid control.
        result["valid_control"] = fg.recovery(nominal, nominal)
        p = dyn.pulse(line(nominal, 0.575, 5.0), dyn.box(5, 0.0, 30.0, 3.0), np.empty((0, 5)), 1.05)
    started = perf_counter_ns()
    result["pulse"] = dyn.shooting(p) if route == "III" else dyn.prediction_check(p)
    result["pulse_ms"] = (perf_counter_ns() - started) * 1e-6
    return result


def summary(values: list[float]) -> dict[str, float | int]:
    """Linear quantiles for wall-clock measurements in ms. Include every attempted query."""
    m, p95, p99 = np.percentile(values, [50, 95, 99])
    return dict(
        n=len(values),
        median_ms=float(m),
        p95_ms=float(p95),
        p99_ms=float(p99),
        max_ms=max(values),
        misses_50ms=sum(v >= 50 for v in values),
    )


def benchmark(repetitions: int = 101, warmup: int = 3) -> dict[str, Any]:
    """Randomized complete blocks over the 21 route-query pairs. No timed file I/O."""
    if repetitions < 1 or warmup < 0:
        raise ValueError("counts")
    begin = perf_counter_ns()
    data = load()
    load_ms = (perf_counter_ns() - begin) * 1e-6
    query = [(r, q) for r in ROUTES for q in TASKS]
    setup: dict[str, float] = {}
    output: dict[str, dict[str, Any]] = {r: {} for r in ROUTES}
    raw: dict[str, dict[str, list[float]]] = {r: {q: [] for q in TASKS} for r in ROUTES}
    physical: dict[str, dict[str, list[float]]] = {r: {q: [] for q in TASKS} for r in ROUTES}
    rng = np.random.default_rng(270102)
    for step in range(-warmup - 1, repetitions):
        for idx in rng.permutation(len(query)):
            route, task = query[idx]
            t0 = perf_counter_ns()
            result = decide(route, task, data)
            elapsed = (perf_counter_ns() - t0) * 1e-6
            pulse_ms = result.pop("pulse_ms")
            if step == -warmup - 1:
                setup[f"{route}/{task}"] = elapsed
                output[route][task] = result
            if result != output[route][task]:
                raise RuntimeError(f"nondeterministic decision for {route}/{task}")
            if step >= 0:
                raw[route][task].append(elapsed)
                physical[route][task].append(pulse_ms)
    tables: dict[str, Any] = {}
    for route in ROUTES:
        rows = raw[route]
        tables[route] = {k: summary(v) for k, v in rows.items()}
        for n in (3, 5):
            values = [v for k, a in rows.items() if output[route][k]["pulse"]["hulls"] == n for v in a]
            tables[route][f"N{n}"] = summary(values)
        tables[route]["pooled"] = summary([v for row in rows.values() for v in row])
    cpu = next(
        (
            x.split(":", 1)[-1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        platform.processor(),
    )
    return dict(
        meta=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            casadi=casadi.__version__,
            cpu=cpu,
            platform=platform.platform(),
            threads_requested=1,
            order_seed=270102,
            warmup=warmup,
            repetitions=repetitions,
            input_hashes=INPUT_HASHES,
            code_sha256={
                x: sha(HERE / x)
                for x in ("route_benchmark.py", "causal.py", "fleet_geometry.py", "shooting.py")
            },
        ),
        load_ms=load_ms,
        first_calls_ms=setup,
        decisions=output,
        latency=tables,
        elapsed_ms=raw,
        physical_ms=physical,
    )


def save(path: Path, value: dict[str, Any]) -> None:
    if not path.resolve().is_relative_to(HERE.parent):
        raise ValueError("outputs must stay in usv_stf_v2")
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def report(b: dict[str, Any]) -> None:
    for key in (*TASKS, "N3", "N5", "pooled"):
        print(
            key.ljust(11),
            "  ".join(f"{r} p95 {b['latency'][r][key]['p95_ms']:8.3f} ms" for r in ROUTES),
        )
    for r in ROUTES:
        for k, row in b["decisions"][r].items():
            print(
                f"{r:>3} {k:<10} {str(row['action']):20} "
                f"local pulse={row['pulse']['valid']} "
                f"min={row['pulse']['min_chord_margin_m']:.6f} m "
                f"{row['pulse'].get('optimizer', '')}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=101)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = benchmark(options.repetitions, options.warmup)
    report(result)
    if options.output:
        save(options.output, result)
