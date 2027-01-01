"""Planar, metric ENU primitives for unclosed or closed polygon rings.

Geometry is the public survey. No controller can ask for a future contact.
"""
from __future__ import annotations

from math import hypot, inf, isfinite

from .types import ChannelMap, Polyline, Vec2

EPS = 1e-11
Edge = tuple[Vec2, Vec2]


def ring(poly: Polyline) -> Polyline:
    """Return an open vertex tuple without repeating the closing vertex."""
    return poly[:-1] if len(poly) > 1 and poly[0] == poly[-1] else poly


def edges(poly: Polyline) -> tuple[Edge, ...]:
    """Closed ring [K,2] to K directed line segments, accepting either winding."""
    vertices = ring(poly)
    return tuple(zip(vertices, vertices[1:] + vertices[:1]))


def dot(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def sub(a: Vec2, b: Vec2) -> Vec2:
    return a[0] - b[0], a[1] - b[1]


def cross(a: Vec2, b: Vec2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def point_segment(p: Vec2, a: Vec2, b: Vec2) -> float:
    """Euclidean distance to a bounded (possibly degenerate) segment."""
    r, d = sub(p, a), sub(b, a)
    z = min(1., max(0., dot(r, d) / max(1e-30, dot(d, d))))
    return hypot(r[0] - d[0] * z, r[1] - d[1] * z)


def intersect_parameter(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> float:
    """Earliest fraction along ab meeting cd, including tangency or collinearity."""
    u, v, w = sub(b, a), sub(d, c), sub(c, a)
    det = cross(u, v)
    if abs(det) > EPS:
        s, t = cross(w, v) / det, cross(w, u) / det
        if -EPS <= s <= 1 + EPS and -EPS <= t <= 1 + EPS:
            return max(0., min(1., s))
        return inf
    if abs(cross(w, u)) > EPS:
        return inf
    norm = dot(u, u)
    if norm < EPS**2:
        return 0. if point_segment(a, c, d) <= EPS else inf
    l, h = sorted((dot(w, u) / norm, dot(sub(d, a), u) / norm))
    return max(0., l) if h >= -EPS and l <= 1 + EPS else inf


def segment_distance(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> float:
    """Minimum distance between the two whole segments, including crossings."""
    if isfinite(intersect_parameter(a, b, c, d)):
        return 0.
    return min(point_segment(a, c, d), point_segment(b, c, d),
               point_segment(c, a, b), point_segment(d, a, b))


def swept_distance(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> float:
    """Minimum simultaneous distance between two moving points, common fraction."""
    return point_segment((0., 0.), sub(a, c), sub(b, d))


def inside(p: Vec2, boundary: tuple[Edge, ...], closed: bool = True) -> bool:
    """Even–odd test on a simple polygon, boundary ownership explicit."""
    x, y = p
    odd = False
    for a, b in boundary:
        if (min(a[0], b[0]) - EPS <= x <= max(a[0], b[0]) + EPS
                and min(a[1], b[1]) - EPS <= y <= max(a[1], b[1]) + EPS
                and point_segment(p, a, b) <= EPS):
            return closed
        if (a[1] > y) != (b[1] > y):
            if x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
                odd = not odd
    return odd


def _check_simple(points: Polyline, polygon: bool) -> None:
    v = ring(points) if polygon else points
    if len(v) < (3 if polygon else 2) or len(set(v)) != len(v):
        raise ValueError("degenerate or repeated survey coordinate")
    seg = edges(v) if polygon else tuple(zip(v, v[1:]))
    if polygon and abs(sum(cross(a, b) for a, b in seg)) < EPS:
        raise ValueError("zero survey area")
    for i, (a, b) in enumerate(seg):
        for j in range(i + 1, len(seg)):
            c, d = seg[j]
            adjacent = j == i + 1 or (polygon and i == 0 and j == len(seg) - 1)
            if adjacent:
                if abs(cross(sub(a, b), sub(c, d))) < EPS and dot(sub(a, b), sub(c, d)) < 0:
                    raise ValueError("survey doubles back on itself")
            elif isfinite(intersect_parameter(a, b, c, d)):
                raise ValueError("self intersection in survey")


def _contained(a: Vec2, b: Vec2, border: tuple[Edge, ...]) -> bool:
    """Check every subsegment, including a chord between two valid vertices."""
    cuts = {0., 1.}
    for c, d in border:
        t = intersect_parameter(a, b, c, d)
        if t < inf:
            cuts.add(t)
        # Collinear overlaps can have two endpoints.
        t = intersect_parameter(b, a, c, d)
        if t < inf:
            cuts.add(1 - t)
    ordered = sorted(cuts)
    return (inside(a, border) and inside(b, border)
            and all(inside((a[0] + (b[0] - a[0]) * (s + t) / 2,
                            a[1] + (b[1] - a[1]) * (s + t) / 2), border)
                    for s, t in zip(ordered, ordered[1:])))


def validate_chart(chart: ChannelMap) -> None:
    """Reject empty, self-crossing or non-contained map components."""
    lat, lon = chart.origin_lat_lon_deg
    if not -89.99 <= lat <= 89.99 or not -180 <= lon <= 180:
        raise ValueError("unsafe tangent-plane origin")
    _check_simple(chart.centerline_en_m, False)
    _check_simple(chart.outer_en_m, True)
    border = edges(chart.outer_en_m)
    for poly in (chart.inner_en_m,) + chart.static_exclusions_en_m:
        _check_simple(poly, True)
        if not all(_contained(a, b, border) for a, b in edges(poly)):
            raise ValueError("polygon outside outer fence")
    if not all(_contained(a, b, border) for a, b in
               zip(chart.centerline_en_m, chart.centerline_en_m[1:])):
        raise ValueError("centerline outside survey")
    for exclusion in chart.static_exclusions_en_m:
        if all(inside(point, edges(exclusion)) for point in chart.inner_en_m):
            raise ValueError("exclusion covers inner fence")


class ConnectedFence:
    """Clip waypoint rays to their first exit from the inner navigable region."""

    def __init__(self, chart: ChannelMap) -> None:
        self.boundary = edges(chart.inner_en_m)
        self.holes = tuple(edges(p) for p in chart.static_exclusions_en_m)
        self.segments = self.boundary + tuple(e for h in self.holes for e in h)
        v = ring(chart.inner_en_m)
        self.box = None
        if len(v) == 4 and not self.holes and all(a[0] == b[0] or a[1] == b[1]
                                                   for a, b in self.boundary):
            x, y = zip(*v)
            self.box = (min(x), max(x), min(y), max(y))

    def clip(self, p: Vec2, q: Vec2) -> Vec2:
        """Return a point on the connected safe prefix of pq, or p when inhibited."""
        x, y = p
        dx, dy = q[0] - x, q[1] - y
        if self.box is not None:
            lo, hi, bot, top = self.box
            if not (lo <= x <= hi and bot <= y <= top):
                return p
            tx = ((hi if dx > 0 else lo) - x) / dx if dx else inf
            ty = ((top if dy > 0 else bot) - y) / dy if dy else inf
            scale = min(1., tx, ty)
        else:
            if not inside(p, self.boundary) or any(inside(p, h) for h in self.holes):
                return p
            # A start exactly on a boundary can still move inward. Treat a
            # tangent touch downstream conservatively as a clipping point.
            probe = (x + 1e-7 * dx, y + 1e-7 * dy)
            if not inside(probe, self.boundary):
                return p
            scale = 1.
            for a, b in self.segments:
                t = intersect_parameter(p, q, a, b)
                if EPS < t < scale:
                    scale = t
        return (x + scale * dx, y + scale * dy)
