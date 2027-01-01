"""CFP T1–T3. Necessary family cuts, exogenous observation trees and side words.

A signed integer is a guard, 0 is true. (g,h) forbids g AND h. Exact rational
atoms are distinct from floating-point screens on curved contact supports.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import inf, isfinite
from typing import Iterable, Iterator, Sequence

import numpy as np

from .geometry import Array, DiskTube, Tube, bank_outer_bound
from .interface import SensorObservation

Number = int | float | Fraction
Pair = tuple[int, int]
Point = tuple[Fraction, Fraction]
Signs = tuple[int, ...]


def _rational(x: Number) -> Fraction:
    """Use the decimal representation of public SI parameters."""
    return Fraction(str(x)) if isinstance(x, float) else Fraction(x)


@dataclass(frozen=True, slots=True)
class Cut:
    """Strict contradiction for an entire declared cell, or a guarded clause."""
    guards: Pair
    sources: tuple[str, str]
    times_s: tuple[float, float]
    lower_m: float
    upper_m: float
    rate_mps: float
    distance_s: float
    deficit_m: float
    enclosure_m: float
    cell: str


def family_cut(lower_inf: float, upper_sup: float, speed_sup: float,
               t: float, u: float, *, distance_sup: float | None = None,
               guards: Pair = (0, 0), sources: tuple[str, str] = ("lower", "upper"),
               cell: str = "singleton", enclosure_m: float = 1e-10) -> Cut | None:
    """T1. Only uniformly applicable outward extrema can eliminate a family."""
    d = abs(t - u) if distance_sup is None else distance_sup
    if (not all(map(isfinite, (lower_inf, upper_sup, speed_sup, d, t, u, enclosure_m)))
            or min(enclosure_m, speed_sup, d) < 0 or d + 1e-12 < abs(t-u)):
        raise ValueError("invalid cell enclosure")
    gap = lower_inf - upper_sup - speed_sup*d - enclosure_m
    if gap <= 0 or (guards[0] and guards[0] == -guards[1]):
        return None
    return Cut(guards, sources, (t, u), lower_inf, upper_sup, speed_sup, d, gap,
               enclosure_m, cell)


def metric(parent: Sequence[int], times: Sequence[Number]) -> list[list[Number]]:
    """Exact tree metric [K,K] for topologically ordered points, root parent 0."""
    if len(parent) != len(times) or not len(times) or parent[0] != 0 or not all(map(isfinite, times)):
        raise ValueError("invalid root or times")
    distance: list[list[Number]] = [[0] * len(times) for _ in times]
    for i in range(1, len(times)):
        p = parent[i]
        if not 0 <= p < i or times[i] <= times[p]:
            raise ValueError("positive edges in parent order required")
        length = times[i] - times[p]
        for j in range(i):
            distance[i][j] = distance[j][i] = distance[p][j] + length
    return distance


@dataclass(frozen=True, slots=True)
class ObservationTree:
    """Nodes carry usable exogenous histories, never a realized future index."""
    parents: tuple[int, ...]
    times_s: tuple[float, ...]
    histories: tuple[tuple[int, ...], ...]
    leaves: tuple[int, ...]
    observed_sign: int = 0
    required_split_s: float | None = None
    no_report: bool = False

    @property
    def distances(self) -> list[list[Number]]:
        return metric(self.parents, self.times_s)

    @classmethod
    def build(cls, now: float, horizon: float,
              events: Sequence[tuple[float, Sequence[int]]]) -> ObservationTree:
        """Expand possible *observations* at effective times. Zero denotes silence.

        A root-to-leaf history is a tuple of received symbols. Symbols arrive
        only after the shared incoming edge. Distinct branches share the node
        at their split, so no discontinuous position jump is possible.
        """
        if not isfinite(now) or not isfinite(horizon) or now >= horizon:
            raise ValueError("non-positive horizon")
        parents, times, histories = [0], [now], [()]
        active: list[tuple[int, tuple[int, ...]]] = [(0, ())]
        previous = now
        for count, (when, symbols) in enumerate(events):
            if (not previous <= when < horizon or (count and when == previous) or not symbols
                    or len(set(symbols)) != len(symbols)):
                raise ValueError("invalid observation epoch or alphabet")
            new = []
            for node, history in active:
                if when > times[node]:
                    parents.append(node)
                    times.append(when)
                    histories.append(history)
                    node = len(times) - 1
                new.extend((node, (*history, symbol)) for symbol in sorted(symbols))
            active = new
            previous = when
        leaves = []
        for node, history in active:
            leaves.append(len(times))
            parents.append(node)
            times.append(horizon)
            histories.append(history)
        return cls(tuple(parents), tuple(times), tuple(histories), tuple(leaves))

    @classmethod
    def from_reports(cls, obs: SensorObservation, horizon: float, normal_en: Array,
                     period_ns: int, delay_ns: int, report_ns: int | None = None,
                     *, guaranteed: bool = False, branching: bool = True,
                     velocity_error: float = 0.0, received_sign: int = 0) -> ObservationTree:
        """A public signed-velocity disclosure model for two opposed requirements.

        There is no field for a future world. A fresh delivered velocity whose
        interval excludes zero is the only distinguishing measurement. The
        public schedule, when supplied, is a *premise*, not an observation.
        """
        if (period_ns <= 0 or delay_ns < 0 or velocity_error < 0
                or received_sign not in (-1, 0, 1) or (guaranteed and report_ns is None)):
            raise ValueError("invalid information model")
        now = obs.at_ns * 1e-9
        signs = set()
        if received_sign:
            signs.add(received_sign)
        for track in obs.traffic:
            sample = track.ground_velocity_mps
            if (sample.quality not in ("measured", "derived") or sample.data is None
                    or sample.capture_ns is None or sample.rx_ns is None
                    or sample.age_upper_ns is None or sample.age_upper_ns > 500_000_000
                    or not 0 <= sample.capture_ns <= sample.rx_ns <= obs.at_ns
                    or (report_ns is not None and sample.rx_ns < report_ns)):
                continue
            speed = float(np.dot(sample.data, normal_en))
            if abs(speed) > velocity_error:
                signs.add(1 if speed > 0 else -1)
        if len(signs) > 1:
            raise ValueError("ambiguous signed report")
        sign = next(iter(signs), 0)
        cutoff = (None if report_ns is None else
                  ((report_ns + period_ns - 1) // period_ns) * period_ns)
        if guaranteed and cutoff is not None and obs.at_ns >= cutoff and not sign and branching:
            raise ValueError("required distinguishing report missing")
        # A delivered observation is available even to the nonbranching
        # controller. Only anticipation of a future disclosure is disabled.
        split = ((max(cutoff or 0, obs.at_ns) + delay_ns) * 1e-9
                 if sign or (branching and cutoff is not None) else horizon)
        missing = not sign and (not guaranteed or not branching or split >= horizon)
        events = [] if sign or split >= horizon else [(split, (-1, 0, 1) if missing else (-1, 1))]
        base = cls.build(now, horizon, events)
        return cls(base.parents, base.times_s, base.histories, base.leaves, sign,
                   horizon if missing else min(split, horizon), missing)


@dataclass(frozen=True, slots=True)
class SideSolution:
    """A satisfying word or implication paths proving a literal contradiction."""
    sides: Signs | None
    contradiction: tuple[Signs, ...] = ()


def _literal(vertex: int) -> int:
    return (-1 if vertex & 1 else 1) * (vertex // 2 + 1)


def _path(adj: list[list[int]], start: int, end: int) -> Signs:
    todo = deque([start])
    previous = {start: -1}
    while todo and end not in previous:
        node = todo.popleft()
        for child in adj[node]:
            if child not in previous:
                previous[child] = node
                todo.append(child)
    out = []
    while end != -1:
        out.append(_literal(end))
        end = previous[end]
    return tuple(reversed(out))


def _implications(k: int, forbidden: Iterable[Pair]) -> list[list[int]] | None:
    """Build the signed graph once. None denotes an unconditional contradiction."""
    if k < 0:
        raise ValueError("negative variable count")
    n = 2 * k
    adj: list[list[int]] = [[] for _ in range(n)]
    for g, h in forbidden:
        if max(abs(g), abs(h)) > k:
            raise ValueError("guard outside sign vocabulary")
        if g == h == 0:
            return None
        if g == -h:
            continue
        g, h = g or h, h or g
        a = 2 * (abs(g) - 1) + int(g < 0)
        b = 2 * (abs(h) - 1) + int(h < 0)
        adj[a].append(b ^ 1)
        adj[b].append(a ^ 1)
    return adj


def _solve_graph(adj: list[list[int]]) -> SideSolution:
    """Nonrecursive Tarjan SCC. Components are emitted in reverse topological order."""
    n = len(adj)
    index, low, comp = [-1] * n, [-1] * n, [-1] * n
    stack: list[int] = []
    count = components = 0
    for root in range(n):
        if index[root] != -1:
            continue
        dfs = [(root, 0)]
        while dfs:
            v, offset = dfs[-1]
            if index[v] == -1:
                index[v] = low[v] = count
                count += 1
                stack.append(v)
            if offset < len(adj[v]):
                w = adj[v][offset]
                dfs[-1] = (v, offset + 1)
                if index[w] == -1:
                    dfs.append((w, 0))
                elif comp[w] == -1:
                    low[v] = min(low[v], index[w])
                continue
            dfs.pop()
            if dfs:
                p = dfs[-1][0]
                low[p] = min(low[p], low[v])
            if low[v] == index[v]:
                while True:
                    w = stack.pop()
                    comp[w] = components
                    if v == w:
                        break
                components += 1
    for v in range(0, n, 2):
        if comp[v] == comp[v+1]:
            return SideSolution(None, (_path(adj, v, v+1), _path(adj, v+1, v)))
    return SideSolution(tuple(1 if comp[i] < comp[i+1] else -1 for i in range(0, n, 2)))


def tarjan(k: int, forbidden: Iterable[Pair]) -> SideSolution:
    """Solve guarded conflicts and retain implication paths for an inconsistent graph."""
    adj = _implications(k, forbidden)
    return SideSolution(None, ((0, 0),)) if adj is None else _solve_graph(adj)


def solve_sides(k: int, forbidden: Iterable[Pair]) -> Signs | None:
    return tarjan(k, forbidden).sides


def side_words(k: int, forbidden: Sequence[Pair]) -> Iterator[Signs]:
    """Enumerate disjoint prefixes lazily with one SCC solve and a reversible trail.

    A chosen literal forces every reachable literal. A conflict on this trail
    invalidates only its prefix. Branch on both signs of the first unassigned
    variable, preferring the original SCC solution. No recursion or graph copies.
    """
    adj = _implications(k, forbidden)
    if adj is None or (preferred := _solve_graph(adj).sides) is None:
        return
    signs = [0] * k
    trail: list[int] = []
    branches = [(0, 0)]  # signed choice (zero at the root), trail length before choice
    while branches:
        choice, mark = branches.pop()
        while len(trail) > mark:
            signs[trail.pop()] = 0
        i = abs(choice)
        if choice:
            pending = [2*(i-1) + int(choice < 0)]
            conflict = False
            while pending:
                vertex = pending.pop()
                row, sign = vertex // 2, 1 - 2*(vertex & 1)
                if signs[row] == -sign:
                    conflict = True
                    break
                if signs[row] == 0:
                    signs[row] = sign
                    trail.append(row)
                    pending.extend(adj[vertex])
            if conflict:
                continue
        while i < k and signs[i]:
            i += 1
        if i == k:
            yield tuple(signs)
        else:
            first = (i+1)*preferred[i]
            branches.extend(((-first, len(trail)), (first, len(trail))))


@dataclass(frozen=True, slots=True)
class Bound:
    """Elementary bound on one node of a metric tree."""
    node: int
    value: Number
    guard: int = 0
    source: str = ""


@dataclass(frozen=True, slots=True)
class Conflict:
    lower: Bound
    upper: Bound
    deficit: Number


@dataclass(frozen=True, slots=True)
class Selection:
    sides: Signs | None
    path: tuple[Number, ...] | None
    conflicts: tuple[Conflict, ...]


def select(k: int, distances: Sequence[Sequence[Number]], rate: Number,
           lower: Sequence[Bound], upper: Sequence[Bound],
           clauses: Sequence[Pair] = ()) -> Selection:
    """T2 finite-node decision and constructive cone envelope. Exact for rationals."""
    n = len(distances)
    if (not n or not isfinite(rate) or rate < 0 or any(len(row) != n for row in distances)
            or any(b.node < 0 or b.node >= n or abs(b.guard) > k or not isfinite(b.value)
                   for b in (*lower, *upper))):
        raise ValueError("bad metric, bound or speed")
    conflicts = []
    for lo, hi in product(lower, upper):
        d = lo.value - hi.value - rate * distances[lo.node][hi.node]
        if d > 0:
            conflicts.append(Conflict(lo, hi, d))
    signs = solve_sides(k, [*clauses, *((c.lower.guard, c.upper.guard) for c in conflicts)])
    if signs is None:
        return Selection(None, None, tuple(conflicts))
    active = [b for b in lower if b.guard == 0 or signs[abs(b.guard)-1]*b.guard > 0]
    floor = min((b.value for b in upper), default=0)
    path = tuple(max((b.value - rate * distances[b.node][i] for b in active), default=floor)
                 for i in range(n))
    return Selection(signs, path, tuple(conflicts))


@dataclass(frozen=True, slots=True)
class Atom:
    """Affine bound on one closed interval in world 0 or 1, including a point."""
    world: int
    start: Number
    end: Number
    slope: Number
    intercept: Number
    guard: int = 0
    source: str = ""

    def __post_init__(self) -> None:
        for name in ("start", "end", "slope", "intercept"):
            object.__setattr__(self, name, _rational(getattr(self, name)))
        if self.world not in (0, 1) or not 0 <= self.start <= self.end:
            raise ValueError("invalid world or active interval")

    @classmethod
    def point(cls, world: int, t: Number, value: Number, guard: int = 0,
              source: str = "") -> Atom:
        return cls(world, t, t, 0, value, guard, source)

    def value(self, t: Fraction) -> Fraction:
        return self.slope*t + self.intercept


@dataclass(frozen=True, slots=True)
class TimedClause:
    """Active iff threshold < split. A closure vertex need not be a strict pair."""
    threshold: Number
    guard: Pair
    sources: tuple[str, str]
    times: Point
    interior: Point

    def witness(self, split: Number) -> Point:
        """Strict violating times for an active clause, also at a tangency limit."""
        r = _rational(split)
        if r <= self.threshold:
            raise ValueError("clause inactive")
        if self.threshold == -inf:
            return self.interior
        alpha = min(Fraction(1), (r - self.threshold)/(2*(max(self.interior)-self.threshold)))
        t, u = self.times
        a, b = self.interior
        return t + alpha*(a-t), u + alpha*(b-u)


def pair_threshold(lo: Atom, hi: Atom, rate: Number) -> TimedClause | None:
    """T3 exact clipping by D±V(t−u) ≥ 0. Test strict interiors before minimization."""
    v = _rational(rate)
    if v <= 0:
        raise ValueError("positive rate required")

    def gap(t: Fraction, u: Fraction) -> Fraction:
        return lo.value(t) - hi.value(u)

    def margin(p: Point, sign: int) -> Fraction:
        return gap(*p) + sign*v*(p[0] - p[1])

    def cap(p: Point) -> Fraction:
        return (p[0] + p[1] - gap(*p)/v) / 2

    vertices = [(lo.start, hi.start), (lo.end, hi.start), (lo.end, hi.end), (lo.start, hi.end)]
    for sign in (-1, 1):
        clipped = []
        for p, q in zip(vertices, vertices[1:] + vertices[:1]):
            a, b = margin(p, sign), margin(q, sign)
            if a >= 0:
                clipped.append(p)
            if a*b < 0:
                alpha = a/(a-b)
                clipped.append((p[0]+alpha*(q[0]-p[0]), p[1]+alpha*(q[1]-p[1])))
        vertices = list(dict.fromkeys(clipped))
        if not vertices:
            return None
    interior = (sum(t for t, _ in vertices) / len(vertices),
                sum(u for _, u in vertices) / len(vertices))
    if min(margin(interior, 1), margin(interior, -1)) <= 0:
        return None
    endpoint = min(vertices, key=cap)
    critical = -inf if lo.world == hi.world else cap(endpoint)
    return TimedClause(critical, (lo.guard, hi.guard), (lo.source, hi.source), endpoint, interior)


def latest_split(k: int, horizon: Number, rate: Number, lower: Sequence[Atom],
                 upper: Sequence[Atom], clauses: Sequence[Pair] = ()
                 ) -> tuple[Fraction | None, Signs | None, tuple[TimedClause, ...]]:
    """Latest usable effective split r* and a maximizing word, with fixed atom domains.

    Solve again at the required split when it precedes r*. At zero rate the
    common path must be constant, regardless of the information schedule.
    """
    end, v = _rational(horizon), _rational(rate)
    if (k < 0 or end < 0 or v < 0 or any(b.end > end or abs(b.guard) > k
                                          for b in (*lower, *upper))):
        raise ValueError("invalid horizon, rate or sign count")
    cuts = []
    for a, b in product(lower, upper):
        if v == 0:
            t = max((a.start, a.end), key=a.value)
            u = min((b.start, b.end), key=b.value)
            if a.value(t) > b.value(u):
                cuts.append(TimedClause(-inf, (a.guard, b.guard), (a.source, b.source),
                                        (t, u), (t, u)))
        elif (cut := pair_threshold(a, b, v)) is not None:
            cuts.append(cut)
    options = sorted({Fraction(0), end, *(c.threshold for c in cuts if 0 <= c.threshold <= end)})
    low, high = 0, len(options)
    best, signs = None, None
    while low < high:
        i = (low + high) // 2
        r = options[i]
        trial = solve_sides(k, [*clauses, *(c.guard for c in cuts if c.threshold < r)])
        if trial is not None:
            best, signs = r, trial
            low = i + 1
        else:
            high = i
    return best, signs, tuple(cuts)


def latest_report_deadline(event_s: Number, separation_m: Number, rate_mps: Number) -> Fraction:
    """Opposed point requirements. This is a deadline on actuation, not packet receipt."""
    v = _rational(rate_mps)
    if v <= 0 or separation_m < 0 or event_s < 0:
        raise ValueError("invalid rate or opposed gate")
    return _rational(event_s) - _rational(separation_m)/(2*v)


def last_receipt_ns(split_s: Number, period_ns: int, delay_ns: int) -> int | None:
    """Latest receipt included at a feasible discrete cutoff, fixed post-cutoff delay."""
    if period_ns <= 0 or delay_ns < 0:
        raise ValueError("invalid clock")
    cutoff = (_rational(split_s)*10**9 - delay_ns) // period_ns
    return None if cutoff < 0 else cutoff * period_ns


@dataclass(frozen=True, slots=True)
class Overlap:
    """One connected open cap, with a necessary abeam atom and sufficient plateau."""
    track_id: str
    member_id: str
    begin_s: float
    end_s: float
    peak_s: float
    lower_m: float
    upper_m: float
    north_m: float
    south_m: float
    radius: float
    closing: float
    circular: bool = False

    @property
    def source(self) -> str:
        return f"{self.track_id}/{self.member_id}"


def _positive_arcs(a: float, b: float, c: float, horizon: float) -> list[tuple[float, float]]:
    """Connected components where a*t²+b*t+c > 0. Isolated zero is not an overlap."""
    roots: list[float] = []
    if a == 0:
        if b:
            roots.append(-c/b)
    elif (disc := b*b-4*a*c) >= 0:
        x = -.5*(b + np.copysign(np.sqrt(disc), b))
        roots.extend((x/a, c/x) if x else (0.,))
    events = sorted({0., horizon, *(r for r in roots if 0 < r < horizon)})
    return [(left, right) for left, right in zip(events, events[1:])
            if (a*(mid := (left+right)/2)+b)*mid+c > 0]


def overlap_components(x: float, relative_speed: float, radius: float, expansion: float,
                       acceleration: float, horizon: float) -> tuple[tuple[float, float], ...]:
    """All intervals where |x+v*t| < radius + expansion*t + acceleration*t²/2."""
    if min(radius, expansion, acceleration, horizon) < 0:
        raise ValueError("negative support parameter")
    positive = _positive_arcs(acceleration/2, expansion-relative_speed, radius-x, horizon)
    negative = _positive_arcs(acceleration/2, expansion+relative_speed, radius+x, horizon)
    return tuple((max(u, t), min(v, w)) for (u, v), (t, w) in product(positive, negative)
                 if max(u, t) < min(v, w))


def encounter_caps(ids: Sequence[str], slots: Array, station: float, speed: float,
                   start: float, end: float, origin: Array, axes: Array,
                   contact: Array, tracks: Sequence[Tube]) -> tuple[Overlap, ...]:
    """Fixed station speed and slots. Cover every fleet-track pair on this edge.

    Convert ENU supports to the local frame. A rotated physical rectangle is
    enclosed for construction only. Its projected box is not an exclusion.
    """
    if end <= start:
        return ()
    out = []
    for track in tracks:
        if isinstance(track, DiskTube):
            c = (track.center(start)-origin) @ axes
            velocity = track.velocity @ axes
            age = start-track.epoch_s+track.clock_s
            eps = float(track.uncertainty(start))
            expansion = track.eps_velocity_mps+age*track.acceleration_mps2
            for i, (xi, eta) in enumerate(slots):
                x = station+xi-c[0]
                closing = speed-velocity[0]
                radius = contact[i]+track.radius_m+eps
                arcs = overlap_components(x, closing, radius, expansion,
                                          track.acceleration_mps2, end-start)
                for left, right in arcs:
                    peak = max(left, min(right, -x/closing)) if closing else (left+right)/2
                    if not left < peak < right:
                        peak = (left+right)/2
                    r = radius+expansion*peak+track.acceleration_mps2*peak**2/2
                    w = np.sqrt(max(0., r*r-(x+closing*peak)**2))
                    ordinate = c[1]+velocity[1]*peak-eta
                    rmax = radius+expansion*right+track.acceleration_mps2*right**2/2
                    first, last = c[1]-eta+velocity[1]*left, c[1]-eta+velocity[1]*right
                    full = (left > 0 and right < end-start and expansion == 0
                            and track.acceleration_mps2 == 0 and velocity[1] == 0)
                    out.append(Overlap(track.track_id, ids[i], start+left, start+right, start+peak,
                                       ordinate+w, ordinate-w, max(first, last)+rmax,
                                       min(first, last)-rmax, r, abs(closing), full))
        else:
            faces = track.faces(np.array([start, end]))
            center = (faces.mean(1)-origin) @ axes
            half = ((faces[:, 1]-faces[:, 0])/2) @ np.abs(axes)
            low, high = center-half, center+half
            for i, (xi, eta) in enumerate(slots):
                r = contact[i]+track.radius_m
                x = station + xi + np.array([0., speed*(end-start)])
                # Both expanded axial faces must overlap. The inequalities are affine.
                enter, leave = 0., 1.
                for f, g in (x-low[:, 0]+r, high[:, 0]-x+r):
                    if max(f, g) <= 0:
                        leave = -1.
                    elif f <= 0:
                        enter = max(enter, f/(f-g))
                    elif g <= 0:
                        leave = min(leave, f/(f-g))
                if enter >= leave:
                    continue
                j = (enter+leave)/2
                low_xy, high_xy = (1-j)*low[0]+j*low[1], (1-j)*high[0]+j*high[1]
                sx = x[0]+j*(x[1]-x[0])
                dx = max(low_xy[0]-sx, sx-high_xy[0], 0.)
                w = np.sqrt(max(0., r*r-dx*dx))
                north = max(high[:, 1])-eta+r
                south = min(low[:, 1])-eta-r
                out.append(Overlap(track.track_id, ids[i], start+enter*(end-start),
                                   start+leave*(end-start), start+j*(end-start),
                                   high_xy[1]-eta+w, low_xy[1]-eta-w, north, south, r, 0.))
    return tuple(out)


def side_conflicts(caps: Sequence[Overlap], bank_lower: Array, bank_upper: Array,
                   rate: float, cell: str, *, offset_error: float = 0.) -> tuple[Cut, ...]:
    """Necessary bank and cone comparisons. For compatible full disks use exact cap extrema.

    bank_lower/upper [K] are *outer* bank bounds at each peak, and offset_error
    is an outward enclosure in metres on each ordinate. Empty cuts do not
    authorize passage. The full smooth construction is always checked.
    """
    if (len(bank_lower) != len(caps) or len(bank_upper) != len(caps)
            or offset_error < 0 or rate < 0):
        raise ValueError("invalid contact cell")
    out: list[Cut] = []

    def add(lo: float, hi: float, t: float, u: float, g: int, h: int,
            source1: str, source2: str) -> None:
        cut = family_cut(lo-offset_error, hi+offset_error, rate, t, u, guards=(g, h),
                         sources=(source1, source2), cell=cell)
        if cut:
            out.append(cut)

    for i, a in enumerate(caps, 1):
        add(a.lower_m, bank_upper[i-1], a.peak_s, a.peak_s, i, 0, a.source, "upper bank")
        add(bank_lower[i-1], a.upper_m, a.peak_s, a.peak_s, 0, -i, "lower bank", a.source)
        for j, b in enumerate(caps, 1):
            if i == j:
                continue
            t, u, lo, hi = a.peak_s, b.peak_s, a.lower_m, b.upper_m
            if (a.circular and b.circular and a.radius == b.radius and a.closing == b.closing
                    and a.closing > 0):
                r, c = a.radius, a.closing
                offset = min(abs(u-t)/2, r*rate/(c*np.hypot(c, rate)))
                change = r-np.sqrt(max(0., r*r-(c*offset)**2))
                shift = np.copysign(offset, u-t)
                t, u, lo, hi = t+shift, u-shift, lo-change, hi+change
            add(lo, hi, t, u, i, -j, a.source, b.source)
    return tuple(out)


def orientation_cut(slots: Array, station: float, time_s: float, bank: Array,
                    erosion: Array, center: Array, separation: Array, *,
                    angle_radius_rad: float, scale_radius: float, residual_radius_m: float,
                    station_radius_m: float, track_slot: int, bank_slot: int,
                    sign: int, ids: Sequence[str], track_id: str, cell: str,
                    guard: int = 0) -> Cut | None:
    """T1 simultaneous cap/bank cut across a free-angle cell on a straight reach.

    slots are R(theta0)P0. Radii bound angular change, ||A-I||, each residual
    and station respectively. Guard 0 is only for an already fixed side.
    """
    if sign not in (-1, 1) or min(angle_radius_rad, scale_radius,
                                  residual_radius_m, station_radius_m) < 0:
        raise ValueError("invalid side or cell")
    radius = np.hypot(slots[:, 0], slots[:, 1])*(angle_radius_rad+scale_radius)+residual_radius_m
    i, j = track_slot, bank_slot
    gap = abs(station+slots[i, 0]-center[0])+radius[i]+station_radius_m
    if gap >= separation[i]:
        return None
    cap = np.sqrt(max(0., separation[i]**2-gap**2))
    try:
        bound = bank_outer_bound(bank, station+slots[j, 0], station_radius_m+radius[j],
                                 erosion[j], upper=sign == 1)
    except ValueError:
        return None
    lo = sign*(center[1]-slots[i, 1])+cap-radius[i]
    hi = sign*(bound-slots[j, 1])+radius[j]
    return family_cut(lo, hi, 0., time_s, time_s, guards=(guard, 0),
                      sources=(f"{track_id}/{ids[i]}", f"bank/{ids[j]}"), cell=cell)
