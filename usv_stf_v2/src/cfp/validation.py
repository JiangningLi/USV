"""Fail-closed v1 value and acquisition validation shared by independent consumers.

Navigation and contact feeds are untrusted. A repeated snapshot may refer to a
previous fix but cannot renew its acquisition epoch or reduce its age.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from typing import Sequence

import numpy as np

from .geometry import Array, ChannelFrame, array2
from .interface import SCHEMA, Mission, Sample, SensorObservation, TrafficTrack, VesselState

NS = 1_000_000_000
MAX_AGE = 500_000_000


def integer(value: object) -> bool:
    return type(value) is int and 0 <= value < 1 << 63


def number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def vector(values: object, n: int) -> bool:
    return isinstance(values, tuple) and len(values) == n and all(number(x) for x in values)


def validate_mission(m: Mission) -> ChannelFrame:
    """Validate immutable mission data before replacing a session."""
    ids = m.member_ids
    if (not isinstance(ids, tuple) or len(ids) < 2 or any(type(i) is not str or not i for i in ids)
            or len(set(ids)) != len(ids) or not isinstance(m.offsets_m, tuple)
            or len(m.offsets_m) != len(ids) or not all(vector(p, 2) for p in m.offsets_m)
            or len(set(m.offsets_m)) != len(ids)):
        raise ValueError("invalid mission labels or slots")
    if (not vector(m.start_finish_s_m, 2)
            or not all(integer(t) and t > 0 for t in (m.deadline_ns, m.nominal_duration_ns,
                                                        m.decision_period_ns))
            or m.decision_period_ns not in (100_000_000, 200_000_000)
            or not all(number(x) and x > 0 for x in (m.max_ground_speed_mps, m.peer_distance_m))
            or not number(m.traffic_margin_m) or m.traffic_margin_m < 0):
        raise ValueError("invalid mission limits")
    chart = m.channel
    if (not vector(chart.origin_lat_lon_deg, 2) or abs(chart.origin_lat_lon_deg[0]) >= 90
            or abs(chart.origin_lat_lon_deg[1]) > 180 or not vector(chart.channel_zero_en_m, 2)
            or not number(chart.channel_yaw_rad) or not isinstance(chart.static_exclusions_en_m, tuple)
            or any(not isinstance(poly, tuple) or not all(vector(p, 2) for p in poly)
                   for poly in (chart.centerline_en_m, chart.outer_en_m, chart.inner_en_m,
                                *chart.static_exclusions_en_m))):
        raise ValueError("invalid chart coordinates")
    frame = ChannelFrame(chart)
    start, finish = m.start_finish_s_m
    if not 0 <= start < finish <= frame.arc[-1] + 1e-9:
        raise ValueError("mission outside centreline")
    return frame


def validate_sample(sample: Sample, dim: int, now_ns: int, max_age_ns: int) -> None:
    """A configured deterministic support is required even when covariance exists."""
    cap, rx, age = sample.capture_ns, sample.rx_ns, sample.age_upper_ns
    if (sample.quality not in ("measured", "derived", "predicted") or not vector(sample.data, dim)
            or not all(map(integer, (cap, rx, age)))
            or not 0 <= cap <= rx <= now_ns or not now_ns - cap <= age <= max_age_ns
            or (sample.source_seq is not None and not integer(sample.source_seq))):
        raise ValueError("missing, invalid, stale or undelivered acquisition")
    cov = sample.covariance
    if cov is not None and (not vector(cov, dim*(dim+1)//2) or min(cov[0], cov[-1]) < 0
                            or (dim == 2 and cov[0]*cov[2] - cov[1]**2 < -1e-12)):
        raise ValueError("invalid covariance")


@dataclass(frozen=True, slots=True)
class NavigationFix:
    """Causally aligned ENU values in the requested ID order, all [N] or [N,2]."""
    position: Array
    velocity: Array
    yaw: Array
    yaw_rate: Array
    radii: Array
    tracks: tuple[TrafficTrack, ...]
    ages_ns: tuple[int, ...]


def estimated_position(state: VesselState | TrafficTrack, now_ns: int) -> Array:
    """Align a real fix once. A predicted position already belongs to the cutoff."""
    p = state.position_m
    v = state.ground_velocity_mps
    dt = 0 if p.quality == "predicted" else (now_ns-p.capture_ns)/NS
    return np.asarray(p.data, dtype=float) + dt*np.asarray(v.data, dtype=float)


class Ingress:
    """Per-consumer history. Validation is atomic across every member and track."""

    def __init__(self) -> None:
        self.last_ns = -1
        self._fields: dict[tuple[str, str], Sample] = {}
        self._tracks: dict[str, int] = {}
        self._radii: dict[str, float] = {}

    def accept(self, obs: SensorObservation, ids: Sequence[str], *, nav_age_ns: int = MAX_AGE,
               track_age_ns: int = MAX_AGE, require_coverage: bool = True) -> NavigationFix:
        now = obs.at_ns
        if (obs.schema != SCHEMA or not integer(obs.decision_index) or not integer(now)
                or now < self.last_ns or not isinstance(obs.members, tuple)
                or not isinstance(obs.traffic, tuple)
                or obs.traffic_coverage not in ("available", "degraded", "unavailable")
                or (require_coverage and obs.traffic_coverage != "available")):
            raise ValueError("schema, time regression or traffic coverage")
        members = {v.vessel_id: v for v in obs.members}
        tracks = {t.track_id: t for t in obs.traffic}
        if (len(members) != len(obs.members) or members.keys() != set(ids)
                or len(tracks) != len(obs.traffic) or members.keys() & tracks.keys()
                or not self._tracks.keys() <= tracks.keys()
                or not all(isinstance(t, str) and t for t in tracks)):
            raise ValueError("duplicated, missing or unknown ID")
        new: dict[tuple[str, str], Sample] = {}
        ages: list[int] = []

        def check(owner: str, field: str, s: Sample, dim: int, limit: int) -> None:
            validate_sample(s, dim, now, limit)
            key = (owner, field)
            old = self._fields.get(key)
            if old is not None:
                same = s.capture_ns == old.capture_ns
                if (s.capture_ns < old.capture_ns or s.rx_ns < old.rx_ns
                        or ((s.source_seq is None) != (old.source_seq is None))
                        or (s.source_seq is not None and
                            (s.source_seq < old.source_seq or (s.source_seq == old.source_seq) != same))
                        or (same and (s.rx_ns != old.rx_ns
                            or s.age_upper_ns < old.age_upper_ns + now - self.last_ns
                            or (s.quality != "predicted" and
                                (s.data != old.data or s.covariance != old.covariance))))):
                    raise ValueError("regressed or refreshed duplicate acquisition")
            new[key] = s
            ages.append(s.age_upper_ns)

        ordered = [members[key] for key in ids]
        for v in ordered:
            key = v.vessel_id
            if (not number(v.radius_m) or v.radius_m <= 0 or self._radii.get(key, v.radius_m) != v.radius_m
                    or (v.fix_type is not None and (not integer(v.fix_type) or v.fix_type < 3))
                    or (v.satellites is not None and not integer(v.satellites))
                    or (v.hdop is not None and (not number(v.hdop) or v.hdop < 0))):
                raise ValueError("invalid member size or navigation fix")
            check(key, "p", v.position_m, 2, nav_age_ns)
            check(key, "v", v.ground_velocity_mps, 2, nav_age_ns)
            check(key, "yaw", v.yaw_rad, 1, nav_age_ns)
            check(key, "rate", v.yaw_rate_radps, 1, nav_age_ns)
            if not -pi <= v.yaw_rad.data[0] < pi:
                raise ValueError("unwrapped yaw")
        for key, t in tracks.items():
            if (not number(t.radius_bound_m) or t.radius_bound_m <= 0
                    or t.evidence not in ("detection", "cooperative", "coasting")
                    or not integer(t.last_detection_ns) or not 0 <= now-t.last_detection_ns <= track_age_ns
                    or t.last_detection_ns < self._tracks.get(key, -1)):
                raise ValueError("invalid or stale contact")
            check(key, "p", t.position_m, 2, track_age_ns)
            check(key, "v", t.ground_velocity_mps, 2, track_age_ns)
        result = NavigationFix(
            array2([estimated_position(v, now) for v in ordered]),
            array2([v.ground_velocity_mps.data for v in ordered]),
            np.array([v.yaw_rad.data[0] for v in ordered], dtype=float),
            np.array([v.yaw_rate_radps.data[0] for v in ordered], dtype=float),
            np.array([v.radius_m for v in ordered], dtype=float),
            tuple(tracks[k] for k in sorted(tracks)), tuple(ages))
        self.last_ns, self._fields = now, new
        self._tracks = {key: t.last_detection_ns for key, t in tracks.items()}
        self._radii = {key: v.radius_m for key, v in members.items()}
        return result
