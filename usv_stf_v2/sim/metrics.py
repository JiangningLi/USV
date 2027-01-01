"""Attempt-level scoring. No scorer output is available to a planner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import math

import numpy as np

from .fossen_plant import Array, FossenPlant, RADIUS
from .scenarios import Scenario
from .types import Endpoint, EpisodeResult, StepMetrics

if TYPE_CHECKING:
    from .harness import EpisodeTrace

DWELL_S = 2.
BUDGET_MS = 50.


@dataclass(frozen=True, slots=True)
class WaitEvidence:
    """Independent post-run audit, with a finite, verified occupancy tube.

    Entry and expiry are absolute seconds. Bounds [N,2] already account for
    hull extent and uncertainty. Passing an idle command is never evidence.
    """
    verified_from_s: float
    expiry_s: float
    lower_m: Array
    upper_m: Array
    approach_verified: bool
    persistence_verified: bool

    def coverage(self, plant: FossenPlant, required_s: float) -> tuple[bool, float]:
        a, b = self.verified_from_s, self.expiry_s
        if (not self.approach_verified or not self.persistence_verified or not 0 <= a < b
                or not math.isfinite(b) or self.lower_m.shape != plant.state[:, :2].shape
                or self.upper_m.shape != self.lower_m.shape or np.any(self.lower_m > self.upper_m)
                or not np.isfinite(self.lower_m).all() or not np.isfinite(self.upper_m).all()):
            return False, max(0., required_s)
        first, last = math.ceil(a * plant.rate_hz), min(plant.index, int(b * plant.rate_hz))
        pos = plant.states[first:last + 1, :, :2]
        valid = np.all((pos >= self.lower_m) & (pos <= self.upper_m), axis=(1,2))
        lost = np.flatnonzero(~valid)
        end = min(plant.time_s, b, (first + lost[0])/plant.rate_hz if len(lost) else b)
        return (bool(len(pos) and not len(lost) and end >= required_s and not plant.contact),
                float(max(0., required_s - end)))


def paired_endpoints(a: EpisodeResult, b: EpisodeResult) -> tuple[Endpoint, Endpoint]:
    """Return both outcomes at the earlier endpoint, including failures and ties."""
    if (a.scenario, a.seed, a.n, a.layout) != (b.scenario, b.seed, b.n, b.layout):
        raise ValueError("unpaired episodes")
    time = min(a.elapsed_s, b.elapsed_s)
    return a.endpoint(time), b.endpoint(time)


def _first(mask: Array, hz: int) -> float | None:
    i = np.flatnonzero(mask)
    return int(i[0]) / hz if len(i) else None


class Recovery:
    """Centred least squares, label, velocity, map and pair tests at native rate."""

    def __init__(self, case: Scenario) -> None:
        self.p0 = np.asarray(case.mission.offsets_m)
        self.p0 = self.p0 - self.p0.mean(0)
        self.fit = np.linalg.pinv(self.p0)
        self.target_map = self.fit @ self.p0  # identity on the identifiable subspace
        self.start, self.finish = case.mission.start_finish_s_m
        self.target = self.p0 + (self.finish, 0.)
        self.peer = case.mission.peer_distance_m
        self.exit_plane = case.passage_planes[1]
        self.n = case.n

    def error(self, xy: Array) -> tuple[Array, Array, Array]:
        """[T,N,2] -> actual centred slot, non-affine residual and operator errors."""
        relative = xy - xy.mean(axis=1, keepdims=True)
        a = self.fit @ relative
        residual = relative - self.p0 @ a
        # Spectral norm of each 2x2 deformation error via trace and determinant.
        dev = a - self.target_map
        tr = np.sum(dev * dev, axis=(1,2))
        det = dev[:,0,0]*dev[:,1,1] - dev[:,0,1]*dev[:,1,0]
        op = np.sqrt(.5 * (tr + np.sqrt(np.maximum(0., tr*tr - 4*det*det))))
        return (np.linalg.norm(relative - self.p0, axis=2),
                np.linalg.norm(residual, axis=2), op)

    def valid(self, states: Array, op: Array, peer_gaps: Array) -> Array:
        """All samples including the dwell endpoints, with labelled terminal errors."""
        xy = states[..., :2]
        return ((np.max(np.linalg.norm(xy - self.target, axis=2), axis=1) <= .30)
                & (np.max(np.hypot(states[..., 3], states[..., 4]), axis=1) <= .06)
                & (op <= .12) & (peer_gaps + 2*RADIUS >= self.peer)
                & (np.min(xy[..., 0], axis=1) - RADIUS >= self.exit_plane))

    def ready(self, plant: FossenPlant) -> bool:
        """Early termination is checked only at decision boundaries after a full dwell."""
        first = plant.index - int(DWELL_S * plant.rate_hz)
        if first < 1 or abs(plant.state[0, 0] - self.target[0, 0]) > .30:
            return False
        states = plant.states[first:plant.index+1]
        if np.max(abs(states[:, :, 3:5])) > .06:
            return False
        _, _, op = self.error(states[..., :2])
        return bool(self.valid(states, op, plant.rows[first-1:plant.index, 0]).all())


def _jerk_rms(jerk: Array, duration: Array) -> float:
    """Weighted by actual hold duration, including an incomplete last control tick."""
    if not len(duration):
        return 0.
    return float(np.sqrt(np.average(np.mean(jerk**2, axis=(1,2)), weights=duration)))


def score(case: Scenario, plant: FossenPlant, trace: "EpisodeTrace", recovery: Recovery,
          *, keep_trace: bool, wait: WaitEvidence | None, truncated: bool) -> EpisodeResult:
    """Batch reduction of every physical substep, preserving prefix and own endpoint."""
    p, hz = plant.index, plant.rate_hz
    x, rows = plant.states[:p+1], plant.rows[:p]
    xy = x[..., :2]
    prog = np.clip(np.min(xy[..., 0] - recovery.p0[:,0], axis=1) - recovery.start,
                   0., recovery.finish-recovery.start) / (recovery.finish-recovery.start)
    slot, residual, op = recovery.error(xy)
    gaps = np.vstack((plant.initial_gaps, rows[:, :4]))
    valid = recovery.valid(x, op, gaps[:,0])
    ticks = np.arange(p+1)
    dwell = (ticks - np.maximum.accumulate(np.where(valid, -1, ticks)) - 1).clip(min=0) / hz
    first = _first(np.max(xy[...,0], axis=1) + RADIUS >= case.passage_planes[0], hz)
    tail = _first(np.min(xy[...,0], axis=1) - RADIUS >= case.passage_planes[1], hz)
    recovered = _first(dwell >= DWELL_S, hz)
    strip_ok = True
    if case.timed_strip:
        # Synthetic portal times use eroded centre coordinates, never end walls.
        a = _first(np.max(xy[...,0], axis=1) >= case.passage_planes[0], hz)
        b = _first(np.min(xy[...,0], axis=1) >= case.passage_planes[1], hz)
        strip_ok = (a is not None and b is not None and b - a <= 7.4 + 1e-12)
    stopped = trace.stop_reason is not None
    clear = plant.contact is None
    success = bool(clear and not stopped and tail is not None and recovered is not None
                   and dwell[-1] >= DWELL_S and plant.time_s >= case.minimum_exposure_s and strip_ok)
    peer, traffic, bank, static = map(float, np.min(gaps, axis=0))
    maxspeed = float(np.max(np.hypot(x[...,3], x[...,4])))
    maxyaw = float(np.max(abs(x[...,5])))
    margin = bool(success and peer + 2*RADIUS >= recovery.peer
                  and min(traffic, static) >= case.mission.traffic_margin_m
                  and bank > 0. and maxspeed <= case.mission.max_ground_speed_mps
                  and maxyaw <= np.pi / 4)
    protected, uncovered = (False, 0.)
    if wait is not None:
        protected, uncovered = wait.coverage(plant, case.duration_s)
        protected = protected and not success
    status = ("collision" if not clear else "margin_complete" if margin else
              "recovered" if success else "protected_wait" if protected else
              "stopped" if stopped else "truncated" if truncated else
              "missed_opening" if not strip_ok else "deadline")
    latency = trace.latency_ms
    intervals: list[StepMetrics] = []
    energy = 0.
    for j, lo in enumerate(range(0, p, hz // 5)):
        hi = min(lo + hz // 5, p)
        block = rows[lo:hi]
        dt = latency[j] if j < len(latency) else None
        e = float(np.sum(block[:, 12]))
        energy += e
        intervals.append(StepMetrics(j, lo / hz, hi / hz, hi-lo, math.ceil((hi-lo)*50/hz), dt,
                                     dt is not None and dt > BUDGET_MS, float(prog[hi]),
                                     *map(float, np.min(block[:, :4], axis=0)), float(slot[hi].max()),
                                     float(dwell[hi]), e))
    return EpisodeResult(
        scenario=case.name, seed=case.seed, n=case.n, layout=case.layout, rate_hz=hz,
        status=status, elapsed_s=plant.time_s, survived=clear, success=success, margin_complete=margin,
        progress=float(prog[-1]), contact=plant.contact, first_entry_s=first, tail_exit_s=tail,
        recovery_time_s=recovered, recovery_dwell_s=float(dwell[-1]), min_peer_gap_m=peer,
        min_traffic_gap_m=traffic, min_bank_gap_m=bank, min_static_gap_m=static,
        formation_rms_m=float(np.sqrt(np.mean(slot**2))), formation_peak_m=float(slot.max()),
        residual_rms_m=float(np.sqrt(np.mean(residual**2))), residual_peak_m=float(residual.max()),
        max_map_error=float(op.max()), max_speed_mps=maxspeed, max_yaw_rate_radps=maxyaw,
        energy_j=energy, applied_jerk_rms=_jerk_rms(trace.applied_jerk, trace.duration_s),
        raw_jerk_rms=_jerk_rms(trace.raw_jerk, trace.duration_s), setup_ms=trace.setup_ms,
        latency_ms=latency, deadline_misses=sum(ms > BUDGET_MS for ms in latency),
        stop_reason=trace.stop_reason, stop_time_s=trace.stop_time_s, protected_wait=protected,
        wait_expiry_s=None if wait is None else wait.expiry_s, uncovered_s=uncovered,
        steps=tuple(intervals), progress_history=prog, trace=trace if keep_trace else None)

