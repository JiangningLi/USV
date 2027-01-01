"""Scalar lateral selection on observation trees. Signed labels are 1-based, 0 means unconditional.

Rational inputs give exact finite comparisons. A floating result is a numerical
screen unless independently enclosed. No outcome here asserts dynamic feasibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import inf
from typing import Iterable, Sequence

Number = int | float | Q
Forbidden = tuple[int, int]


@dataclass(frozen=True)
class Bound:
    """At node i, require b >= value (lower list) or b <= value (upper list)."""

    node: int
    value: Number
    guard: int = 0
    source: str = ""


@dataclass(frozen=True)
class Conflict:
    lower: Bound
    upper: Bound
    deficit: Number


@dataclass(frozen=True)
class Selection:
    """A fixed point on each node [n], one sign per component [k], all cuts."""

    sides: tuple[int, ...] | None
    path: tuple[Number, ...] | None
    conflicts: tuple[Conflict, ...]


def metric(parent: Sequence[int], t: Sequence[Number]) -> list[list[Number]]:
    """Return [n,n] elapsed-time metric. Parents precede children. Root points to itself."""
    if not t or len(parent) != len(t) or parent[0] != 0:
        raise ValueError("root/size")
    d: list[list[Number]] = [[0] * len(t) for _ in t]
    for i, p in enumerate(parent[1:], 1):
        if not 0 <= p < i or t[i] <= t[p]:
            raise ValueError("positive edges in parent order required")
        for j in range(i):
            d[i][j] = d[j][i] = d[p][j] + (t[i] - t[p])
    return d


def active(g: int, signs: Sequence[int]) -> bool:
    return g == 0 or signs[abs(g) - 1] == (1 if g > 0 else -1)


def solve_sides(k: int, forbidden: Iterable[Forbidden]) -> tuple[int, ...] | None:
    """Iterative Kosaraju. Forbid g AND h, so g implies !h and h implies !g."""
    if k < 0:
        raise ValueError("component count")
    adj: list[list[int]] = [[] for _ in range(2 * k)]
    rev: list[list[int]] = [[] for _ in range(2 * k)]
    for g, h in forbidden:
        if max(abs(g), abs(h)) > k:
            raise ValueError("guard out of range")
        if g == h == 0:
            return None
        if g == -h:
            continue
        g, h = g or h, h or g
        i = 2 * (abs(g) - 1) + int(g < 0)
        j = 2 * (abs(h) - 1) + int(h < 0)
        for a, b in ((i, j ^ 1), (j, i ^ 1)):
            adj[a].append(b)
            rev[b].append(a)
    finish: list[int] = []
    visited = [False] * len(adj)
    for root in range(len(adj)):
        if visited[root]:
            continue
        pending = [root]
        while pending:
            v = pending.pop()
            if v < 0:
                finish.append(~v)
            elif not visited[v]:
                visited[v] = True
                pending.append(~v)
                pending.extend(adj[v])
    comp = [-1] * len(adj)
    for idx, root in enumerate(reversed(finish)):
        if comp[root] >= 0:
            continue
        pending = [root]
        while pending:
            v = pending.pop()
            if comp[v] < 0:
                comp[v] = idx
                pending.extend(rev[v])
    if any(comp[i] == comp[i + 1] for i in range(0, 2 * k, 2)):
        return None
    return tuple(1 if comp[i] > comp[i + 1] else -1 for i in range(0, 2 * k, 2))


def select(
    k: int, d: Sequence[Sequence[Number]], rate: Number, low: Sequence[Bound], high: Sequence[Bound]
) -> Selection:
    """Finite-node test with a constructive Lipschitz envelope and conflict provenance."""
    if rate < 0 or not d or any(len(row) != len(d) for row in d):
        raise ValueError("metric dimensions/rate")
    if any(not 0 <= a.node < len(d) or abs(a.guard) > k for a in (*low, *high)):
        raise ValueError("bound index")
    cuts: list[Conflict] = []
    for a, b in product(low, high):
        gap = a.value - b.value - rate * d[a.node][b.node]
        if gap > 0:
            cuts.append(Conflict(a, b, gap))
    signs = solve_sides(k, ((c.lower.guard, c.upper.guard) for c in cuts))
    if signs is None:
        return Selection(None, None, tuple(cuts))
    used = [a for a in low if active(a.guard, signs)]
    # A free lower envelope needs an artificial floor below every upper bound.
    floor = min((a.value for a in high), default=0)
    path = tuple(
        max((a.value - rate * d[a.node][i] for a in used), default=floor) for i in range(len(d))
    )
    return Selection(signs, path, tuple(cuts))


@dataclass(frozen=True)
class Atom:
    """Closed, affine lower or upper on [start,end], in world 0 or 1."""

    world: int
    start: Q
    end: Q
    slope: Q
    intercept: Q
    guard: int = 0
    source: str = ""

    def __post_init__(self) -> None:
        if self.start > self.end or self.world not in (0, 1):
            raise ValueError("active domain or world")

    def value(self, t: Q) -> Q:
        return self.slope * t + self.intercept

    @staticmethod
    def point(world: int, t: Number, value: Number, guard: int = 0, source: str = "") -> Atom:
        return Atom(world, Q(t), Q(t), Q(0), Q(value), guard, source)


@dataclass(frozen=True)
class TimedClause:
    """Forbid both guards above threshold. Times are a limit, interior is strictly active."""

    threshold: Number
    guard: Forbidden
    sources: tuple[str, str]
    times: tuple[Q, Q]
    interior: tuple[Q, Q]

    def witness(self, r: Q) -> Point:
        """Produce a strict violated pair for a specific infeasible split, including open edges."""
        if r <= self.threshold:
            raise ValueError("inactive clause")
        if self.threshold == -inf:
            return self.interior
        # For a strict pair, cap < min(t,u) <= max coordinates of this point.
        # Mix into the relative interior, keeping cap strictly below r.
        upper = max(self.interior)
        alpha = min(Q(1), (r - self.threshold) / (2 * (upper - self.threshold)))
        return (
            self.times[0] + alpha * (self.interior[0] - self.times[0]),
            self.times[1] + alpha * (self.interior[1] - self.times[1]),
        )


Point = tuple[Q, Q]


def pair_threshold(lo: Atom, hi: Atom, rate: Q) -> TimedClause | None:
    """Exact two-dimensional rational clipping. Also handles zero-length pieces.

    A pair can constrain the split only where D>V|t-u|. Clip the closure with
    both half-planes and test a strict interior witness before taking the infimum.
    """
    if rate <= 0:
        raise ValueError("positive lateral speed required")

    def gap(p: Point) -> Q:
        return lo.value(p[0]) - hi.value(p[1])

    def half(p: Point, sign: int) -> Q:
        return gap(p) - sign * rate * (p[0] - p[1])

    poly = [(lo.start, hi.start), (lo.end, hi.start), (lo.end, hi.end), (lo.start, hi.end)]
    for s in (1, -1):
        out: list[Point] = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            gp, gq = half(p, s), half(q, s)
            if gp >= 0:
                out.append(p)
            if (gp > 0 > gq) or (gp < 0 < gq):
                lam = gp / (gp - gq)
                out.append((p[0] + lam * (q[0] - p[0]), p[1] + lam * (q[1] - p[1])))
        poly = out
        if not poly:
            return None
    if any(max(half(p, s) for p in poly) <= 0 for s in (-1, 1)):
        return None

    def cap(p: Point) -> Q:
        return (sum(p) - gap(p) / rate) / 2

    p = min(poly, key=cap)
    threshold = -inf if lo.world == hi.world else cap(p)
    center = (sum(x for x, _ in poly) / len(poly), sum(y for _, y in poly) / len(poly))
    return TimedClause(threshold, (lo.guard, hi.guard), (lo.source, hi.source), p, center)


def latest_split(
    k: int, horizon: Q, rate: Q, lower: Sequence[Atom], upper: Sequence[Atom]
) -> tuple[Q | None, tuple[int, ...] | None, list[TimedClause]]:
    """Maximize r over all 2-SAT side assignments on fixed affine data, without 2**k search."""
    if (
        rate <= 0
        or k < 0
        or horizon < 0
        or any(a.start < 0 or a.end > horizon or abs(a.guard) > k for a in (*lower, *upper))
    ):
        raise ValueError("horizon or guard")
    cuts = [c for a, b in product(lower, upper) if (c := pair_threshold(a, b, rate)) is not None]
    options = sorted({Q(0), horizon, *(Q(c.threshold) for c in cuts if 0 <= c.threshold <= horizon)})
    left, right = 0, len(options)
    best: Q | None = None
    signs: tuple[int, ...] | None = None
    while left < right:
        mid = (left + right) // 2
        r = options[mid]
        assign = solve_sides(k, (c.guard for c in cuts if c.threshold < r))
        if assign is None:
            right = mid
        else:
            best, signs = r, assign
            left = mid + 1
    return best, signs, cuts
