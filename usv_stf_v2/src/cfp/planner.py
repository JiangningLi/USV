"""Layer 1 of Causal Fleet Passage.

Only reset(Mission) and decide(SensorObservation) cross the policy boundary.
The finite, anytime search keeps necessary contradictions, failed constructions,
and continuous witnesses distinct. A control lease never extends a proof.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import atan2, ceil, hypot, inf, isfinite, pi, sqrt
from time import perf_counter_ns
from typing import Iterable, Literal, Sequence

import numpy as np

from .adapter import command_type_for
from .causal_tree import (Atom, Bound, Cut, ObservationTree, Overlap, Signs, encounter_caps,
                          family_cut, last_receipt_ns, latest_split, orientation_cut, select,
                          side_conflicts, side_words)
from .geometry import (Array, ChannelFrame, DiskTube, FleetGeometry, RectangleTube,
                       SignedOrder, StripWindow, Tube, centroid_band, chord_distance,
                       contains, cross, dot, edge_distances, monotone_banks, norm, rotation,
                       strip_window)
from .interface import FormationCommand, Mission, SensorObservation, TrafficTrack
from .tracker import SERVICE_FLOOR, SOFTWARE_LIMIT, speed_envelope, velocity_proposal
from .validation import NS, Ingress, NavigationFix, integer, validate_mission
from .witness import (Domain, Limits, MotionBuilder, Refuge, Trajectory, Verification,
                      gate_occupancy, passage_times, refuge_sites, terminal_dwell, verify)

Mode = Literal["PASS_AND_RECOVER", "PROTECTED_WAIT", "UNRESOLVED_STOP"]


@dataclass(frozen=True, slots=True)
class TimedGate:
    """Shared application-level premise for opposed, all-label gate requirements.

    The sign is measured from a delivered transverse velocity. Neither a
    schedule nor a guaranteed observation is a field in the v1 mission.
    """
    axial_m: tuple[float, float]
    window_s: tuple[float, float]
    lateral_m: float
    recover_by_s: float
    report_s: float | None = None
    guaranteed: bool = False
    clearance_m: float = .12

    def __post_init__(self) -> None:
        if (not 0 <= self.axial_m[0] < self.axial_m[1] < inf
                or not 0 < self.window_s[0] < self.window_s[1] < self.recover_by_s < inf
                or not 0 < self.lateral_m < inf or not 0 <= self.clearance_m < inf
                or (self.report_s is not None and not 0 <= self.report_s < inf)
                or (self.guaranteed and self.report_s is None)):
            raise ValueError("invalid public gate")


@dataclass(frozen=True, slots=True)
class Portal:
    """Public, already eroded crossing planes and opening, with optional strip premise."""
    entrance_m: float
    exit_m: float
    window_s: tuple[float, float]
    width_m: float | None = None
    axial_speed_mps: float | None = None
    duration_s: float | None = None

    def __post_init__(self) -> None:
        if (not 0 <= self.entrance_m < self.exit_m < inf
                or not 0 <= self.window_s[0] < self.window_s[1] < inf
                or any(x is not None and not 0 < x < inf
                       for x in (self.width_m, self.axial_speed_mps, self.duration_s))):
            raise ValueError("invalid portal")


@dataclass(frozen=True, slots=True)
class CFPConfig:
    """One software comparison profile. Bounds are premises, never fit to a hidden driver."""
    enable_deformation: bool = True
    enable_rotation: bool = True
    enable_speed_coord: bool = True
    enable_family_cuts: bool = True
    enable_causal_branching: bool = True
    enable_nonaffine_residual: bool = True
    enable_bank_refuge: bool = True
    enable_uncertainty_inflation: bool = True
    limits: Limits = Limits()
    tracking_error_m: float = .18
    tracking_speed_error_mps: float = .32
    bank_margin_m: float = 0.
    peer_margin_m: float = 0.
    eroded_peer_m: float | None = None
    max_residual_m: float | None = None
    epsilon_p_m: float = .008
    epsilon_v_mps: float = .006
    contact_acceleration_mps2: float = 0.
    delayed_braking_m: float = 0.
    clock_uncertainty_s: float = 0.
    required_until_s: float | None = None
    forecast_expiry_s: float | None = None
    dwell_s: float = 2.
    delivery_ns: int = 100_000_000
    budget_ms: float = 50.
    angles_deg: tuple[float, ...] = (40., -40., 30., -30., 60., -60.)
    max_trials: int = 12
    max_words: int = 4
    gate: TimedGate | None = None
    portal: Portal | None = None
    orders: tuple[SignedOrder, ...] = ()
    wait_brake_s: float | None = None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if name.startswith("enable_") and type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (not all(0 <= x < inf for x in (
                self.tracking_error_m, self.tracking_speed_error_mps, self.bank_margin_m,
                self.peer_margin_m, self.epsilon_p_m, self.epsilon_v_mps, self.clock_uncertainty_s,
                self.contact_acceleration_mps2, self.delayed_braking_m))
                or any(x is not None and not 0 < x < inf for x in (
                    self.required_until_s, self.forecast_expiry_s, self.eroded_peer_m,
                    self.wait_brake_s))
                or (self.max_residual_m is not None and not 0 <= self.max_residual_m < inf)
                or not 0 < self.budget_ms < inf or not 0 < self.dwell_s < inf
                or not integer(self.delivery_ns)
                or not all(integer(i) and i > 0 for i in (self.max_words, self.max_trials))
                or not all(isfinite(angle) for angle in self.angles_deg)
                or (self.contact_acceleration_mps2 > 0 and self.delayed_braking_m > 0)):
            raise ValueError("invalid timing, search, tracking or forecast profile")


@dataclass(frozen=True, slots=True)
class AuditRecord:
    """Private decision evidence. Tape rows use reference_member_ids, speeds use wire order."""
    decision_index: int
    at_ns: int
    mode: Mode
    reason: str
    input_digest: str
    lease_until_ns: int
    wall_ms: float
    cell_count: int
    side_count: int
    tested_words: int
    cuts: tuple[Cut, ...]
    rejections: tuple[str, ...]
    deadline_s: float | None
    last_receipt_ns: int | None
    effective_split_s: float | None
    no_report: bool
    branch_count: int
    selected_cell: str
    sides: Signs
    hold_from_s: float | None
    expiry_s: float | None
    completion_s: float | None
    arrival_s: float | None
    first_entry_s: float | None
    tail_exit_s: float | None
    worst_bank_m: float | None
    worst_peer_m: float | None
    worst_traffic_m: float | None
    max_residual_m: float
    ages_ns: tuple[int, ...]
    tracks: tuple[Tube, ...]
    speed_envelope_mps: tuple[tuple[float, float], ...]
    rechecked: bool
    timed_out: bool
    open_cells: int
    search_exhausted: bool
    committed_until_s: float | None
    reference_member_ids: tuple[str, ...]
    evidence: str
    condition: str
    reference: tuple[Trajectory, ...] = field(repr=False)


@dataclass(slots=True)
class _Search:
    start_ns: int
    stop_ns: int
    cells: int = 0
    signs: int = 0
    words: int = 0
    open_cells: int = 0
    cuts: list[Cut] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    deadline: float | None = None
    receipt: int | None = None
    tree: ObservationTree | None = None
    rechecked: bool = False
    exhausted: bool = False
    best: _Plan | None = None

    def guard(self) -> None:
        if perf_counter_ns() >= self.stop_ns:
            raise TimeoutError("search budget exhausted")

    def reject(self, cell: str, reason: str) -> None:
        self.open_cells += 1
        self.rejected.append(f"{cell} ({reason})")

    def consider(self, plan: _Plan) -> None:
        if self.best is None or plan.key < self.best.key:
            self.best = plan


@dataclass(frozen=True, slots=True)
class _Plan:
    mode: Mode
    cell: str
    paths: tuple[Trajectory, ...]
    signs: Signs
    checks: tuple[Verification, ...]
    arrival: float
    completion: float
    entry: float | None = None
    tail: float | None = None
    split: float | None = None
    worlds: Signs = (0,)
    residual: float = 0.
    deadline: float | None = None
    last_rx: int | None = None
    components: int = 0

    @property
    def key(self) -> tuple[int, float, float, float, str, Signs]:
        passing = self.mode == "PASS_AND_RECOVER"
        return (int(not passing), self.completion if passing else -self.paths[0].expiry_s,
                -min(c.reserve_m for c in self.checks), max(p.energy() for p in self.paths),
                self.cell, self.signs)


@dataclass(frozen=True, slots=True)
class _Shape:
    name: str
    rows: Array
    angle: float = 0.
    residual: float = 0.
    staged: bool = False


@dataclass(frozen=True, slots=True)
class _Cruise:
    speed: float
    start: float
    station: float
    end: float
    arrival: float
    expiry: float
    initial: float
    ramp: float
    delay: float

    def station_at(self, t: float | Array) -> float | Array:
        return self.station+self.speed*(t-self.start)


def _rows(x: Array) -> tuple[tuple[float, float], ...]:
    return tuple((float(a), float(b)) for a, b in x)


def _equal_arm_v(p: Array) -> int | None:
    """Check the T4 template premise, independent of nominal row labels and orientation."""
    if len(p) < 3 or len(p) % 2 == 0:
        return None
    k = (len(p)-1)//2
    for origin in p:
        delta = p-origin
        candidates = delta[norm(delta) > 0]
        for u in candidates:
            on = np.abs(cross(candidates, u)) <= 1e-9
            if on.sum() != k:
                continue
            first, second = candidates[on], candidates[~on]
            a, b = first[norm(first).argmin()], second[norm(second).argmin()]
            if abs(cross(a, b)) <= 1e-9:
                continue
            if all(np.allclose(group[np.argsort(norm(group))], step*np.arange(1, k+1)[:, None],
                               atol=1e-10, rtol=1e-10)
                   for group, step in ((first, a), (second, b))):
                return k
    return None


class CFPPlanner:
    """Deterministic, labelled online search. Instance state belongs to one mission only."""

    def __init__(self, config: CFPConfig | None = None):
        self.config = config or CFPConfig()
        self.mission: Mission | None = None
        self.last_audit: AuditRecord | None = None
        self.audit_log: list[AuditRecord] = []

    def reset(self, mission: Mission) -> None:
        """Reset all local commitments and histories, validating the chart and bindings."""
        self.mission = None
        self.audit_log.clear()
        self.last_audit = None
        self._prior: _Plan | None = None
        self._seen = Ingress()
        self._last_index: int | None = None
        self._received_sign = 0
        self._history: dict[str, list[tuple[float, ...]]] = {}
        self._brake_tubes: dict[str, RectangleTube] = {}
        self._initial_support: dict[str, Tube] = {}
        self._speed: Array | None = None
        self._commands: list[FormationCommand] = []
        self._profile = self.config
        self._command_type = command_type_for(mission)
        self.frame = validate_mission(mission)
        cfg = self.config
        if (cfg.delivery_ns > mission.decision_period_ns
                or (cfg.gate is not None and cfg.gate.recover_by_s >= mission.deadline_ns/NS)):
            raise ValueError("profile incompatible with mission clocks")
        self.period = mission.decision_period_ns/NS
        self.delay = cfg.delivery_ns/NS
        self.cap = min(mission.max_ground_speed_mps, SOFTWARE_LIMIT)
        self.limits = replace(cfg.limits, speed_mps=min(self.cap, cfg.limits.speed_mps))
        self.nominal = min((mission.start_finish_s_m[1]-mission.start_finish_s_m[0])
                           / (mission.nominal_duration_ns/NS), self.limits.speed_mps)
        # Coordinate order makes roundoff and sign tie breaks invariant to ID
        # renaming and permutation. Wire order is restored only at the boundary.
        offsets = np.asarray(mission.offsets_m)
        self._order = np.lexsort((offsets[:, 1], offsets[:, 0]))
        self._wire = np.argsort(self._order)
        self.ids = tuple(mission.member_ids[i] for i in self._order)
        self.fleet = FleetGeometry(offsets[self._order])
        self._arms = _equal_arm_v(self.fleet.P0)
        if any(max(o.i, o.j, o.k) >= self.fleet.n for o in cfg.orders):
            raise ValueError("unknown signed-order member")
        self._orders = tuple(SignedOrder(int(self._wire[o.i]), int(self._wire[o.j]),
                                         int(self._wire[o.k]), o.sign, o.minimum_m2)
                             for o in cfg.orders)
        if any(o.margin(self.fleet.P0) < 0 or abs(cross(
                self.fleet.P0[o.j]-self.fleet.P0[o.i],
                self.fleet.P0[o.k]-self.fleet.P0[o.i])) <= 1e-10 for o in self._orders):
            raise ValueError("signed order requires a compatible noncollinear nominal triple")
        self.origin, self.axes = self.frame.line[0], self.frame.axes
        self.tangent, self.normal = self.axes.T
        self._outer = (self.frame.outer-self.origin) @ self.axes
        self.banks = monotone_banks(self._outer) if self.frame.straight else None
        self._nominal_en = self.fleet.P0 @ self.axes.T
        self._deadline = mission.deadline_ns/NS
        self._expiry = min(self._deadline, cfg.forecast_expiry_s or self._deadline)
        self._required = cfg.required_until_s or self._deadline
        self._digest = sha256(repr((mission, cfg)).encode())
        self.mission = mission

    @property
    def audit(self) -> AuditRecord | None:
        """Most recent private decision evidence. Never sent to the dispatcher."""
        return self.last_audit

    def strip_window(self, width_m: float, length_m: float, peer_m: float,
                     speed_mps: float, opening_s: float) -> StripWindow:
        """Exact T4 ticket test for the registered V, independent of the dynamic search."""
        if self.mission is None or self._arms is None:
            raise ValueError("equal-step V premise missing")
        return strip_window(self._arms, width_m, length_m, peer_m, speed_mps, opening_s,
                            affine=not (self.config.enable_nonaffine_residual
                                        and self.config.enable_deformation))

    def _forecast(self, track: TrafficTrack, now_ns: int) -> Tube:
        """Use real capture epochs and only reports already accepted by the ingress."""
        cfg = self.config
        p, v = track.position_m, track.ground_velocity_mps
        epoch = now_ns if p.quality == "predicted" else p.capture_ns
        v_epoch = now_ns if v.quality == "predicted" else v.capture_ns
        clock = max(p.age_upper_ns-(now_ns-p.capture_ns),
                    v.age_upper_ns-(now_ns-v.capture_ns))/NS + cfg.clock_uncertainty_s
        ep, ev, acc = cfg.epsilon_p_m, cfg.epsilon_v_mps, cfg.contact_acceleration_mps2
        if not cfg.enable_uncertainty_inflation:
            ep = ev = acc = clock = 0.
        # Predictions at the cutoff carry acquisition uncertainty forward.
        if p.quality == "predicted":
            elapsed = (now_ns-p.capture_ns)/NS
            ep += ev*elapsed+.5*acc*elapsed**2
            ev += acc*elapsed
        ev += acc*abs(epoch-v_epoch)/NS
        if cfg.delayed_braking_m and cfg.enable_uncertainty_inflation:
            if epoch != v_epoch or p.quality == "predicted" or v.quality == "predicted":
                raise ValueError("delayed-brake support requires simultaneous real fixes")
            key = track.track_id
            fixes = self._history.setdefault(key, [])
            if not fixes or epoch/NS > fixes[-1][0]:
                fixes.append((epoch/NS, *p.data, *v.data))
                if len(fixes) > 128:
                    del fixes[1]
            ep += (float(np.linalg.norm(v.data))+ev)*clock
            # A support derived before a possible brake may be retained only
            # while the newly delivered position is consistent with its faces.
            prior = self._brake_tubes.get(key)
            if prior is not None:
                faces = prior.faces(epoch/NS)
                if (np.any(p.data < faces[0]-ep) or np.any(p.data > faces[1]+ep)
                        or track.radius_bound_m > prior.radius_m):
                    raise ValueError("lost delayed-braking support")
            try:
                tube = RectangleTube.from_fixes(key, fixes, track.radius_bound_m, ep, ev,
                                                cfg.delayed_braking_m)
            except ValueError:
                if prior is None:
                    raise
                return prior
            self._brake_tubes[key] = tube
            return tube
        fresh = DiskTube(track.track_id, p.data, v.data, epoch/NS, track.radius_bound_m,
                         ep, ev, acc, clock)
        previous = self._initial_support.get(track.track_id)
        if (isinstance(previous, DiskTube) and acc == 0 and previous.acceleration_mps2 == 0
                and previous.radius_m >= track.radius_bound_m and epoch/NS >= previous.epoch_s
                and norm(previous.velocity-fresh.velocity) <= previous.eps_velocity_mps+ev
                and norm(previous.center(epoch/NS)-fresh.position)
                    <= previous.uncertainty(epoch/NS)+fresh.uncertainty(epoch/NS)):
            # Under the fixed CV model, conditioning on a consistent fix
            # intersects the prior history set. Retaining the larger prior
            # outer enclosure is conservative and avoids moving the route
            # with independent velocity noise every 200 ms.
            return previous
        return fresh

    def _domain(self, fix: NavigationFix, now_ns: int) -> Domain:
        cfg, m, f = self.config, self.mission, self.fleet
        errors = np.full(f.n, cfg.tracking_error_m)
        peer = f.peer_limits(fix.radii, errors, m.peer_distance_m, cfg.peer_margin_m)
        if cfg.eroded_peer_m is not None:
            if np.any(cfg.eroded_peer_m < np.maximum(m.peer_distance_m,
                                                     fix.radii[f.i]+fix.radii[f.j])):
                raise ValueError("eroded peer floor below physical separation")
            peer = np.full(len(f.i), cfg.eroded_peer_m)
        tracks = tuple(self._forecast(t, now_ns) for t in fix.tracks)
        return Domain(f, self.frame.outer, self.frame.holes,
                      fix.radii+errors+cfg.bank_margin_m, peer,
                      fix.radii+errors+m.traffic_margin_m, tracks, self.limits,
                      self.normal, self._orders, cfg.portal.axial_speed_mps if cfg.portal else None)

    def _check_capture(self, fix: NavigationFix, domain: Domain) -> None:
        """Independent of a fitted map. Check every physical pair and old-action prefix."""
        f, p, v = self.fleet, fix.position, fix.velocity
        if not contains(self.frame.outer, p, boundary=False).all() or not contains(self.frame.inner, p).all():
            raise ValueError("outside navigation fence")
        if np.any(norm(v) > self.cap + 1e-12) or np.any(np.abs(fix.yaw_rate) >= pi/4):
            raise ValueError("measured speed or yaw rate outside profile")
        if np.any(np.cos(fix.yaw)*self.tangent[0]+np.sin(fix.yaw)*self.tangent[1] < 0.):
            raise ValueError("bow reversal requires capture")
        next_p = p+v*self.delay
        relative = p[f.i]-p[f.j]
        peer = np.maximum(self.mission.peer_distance_m, fix.radii[f.i]+fix.radii[f.j])
        if np.any(chord_distance(relative, next_p[f.i]-next_p[f.j]) < peer):
            raise ValueError("physical peer separation")
        if any(order.margin(p) < 0 for order in domain.orders):
            raise ValueError("signed order at cutoff")
        for boundary in (domain.outer, *domain.holes):
            if np.any(edge_distances(boundary, p).min(1) <= fix.radii):
                raise ValueError("uncovered initial bank or exclusion")
        if any(contains(hole, p).any() for hole in domain.holes):
            raise ValueError("inside static exclusion")

    def _reference_state(self, fix: NavigationFix) -> tuple[Array, Array, float, float, float]:
        """Choose an incoming trim inside the registered position and velocity sets."""
        cfg = self.config
        local = (fix.position-self.origin) @ self.axes
        s, b = map(float, local.mean(0))
        start = self.mission.start_finish_s_m[0]
        if abs(s-start) < .025:
            s = start
        if abs(b) < .025:
            b = 0.
        nominal = self.fleet.P0 + (s, b)
        if norm(local-nominal).max() <= cfg.tracking_error_m + 1e-11:
            local = nominal
        else:
            s, b = map(float, local.mean(0))
            fit = self.fleet.fit(local)
            if not cfg.enable_deformation:
                theta = atan2(fit.F[1, 0], fit.F[0, 0]) if cfg.enable_rotation else 0.
                local = self.fleet.compose(fit.center, rotation(theta))
            else:
                F = fit.F.copy()
                if not cfg.enable_rotation:
                    F[1, 0] = 0.
                local = self.fleet.compose(fit.center, F, fit.Y if cfg.enable_nonaffine_residual else None)
            if (cfg.max_residual_m is not None
                    and norm(self.fleet.fit(local).Z).max() > cfg.max_residual_m+1e-12):
                raise ValueError("incoming residual outside selected class")
            if norm((local @ self.axes.T+self.origin)-fix.position).max() > cfg.tracking_error_m+1e-10:
                raise ValueError("incoming labelled offsets outside selected class")
        speed = float(np.mean(fix.velocity @ self.tangent))
        if abs(speed-self.nominal) < .025:
            speed = self.nominal
        if abs(speed) < .025:
            speed = 0.
        if speed < 0 or speed > self.limits.speed_mps+1e-10:
            raise ValueError("incoming trim outside reference limits")
        v = np.broadcast_to(speed*self.tangent, fix.position.shape)
        if norm(fix.velocity-v).max() > cfg.tracking_speed_error_mps+1e-10:
            raise ValueError("no verified ingress velocity")
        return local @ self.axes.T+self.origin, v, s, b, speed

    def _cruise(self, start: float, station: float, initial: float, speed: float) -> _Cruise:
        """Integrate the committed interval, speed ramp, cruise and terminal brake."""
        if speed <= 0 or speed > self.limits.speed_mps or self.cap < SERVICE_FLOOR:
            raise ValueError("unavailable cruise speed")
        a = min(self.limits.acceleration_mps2*.96, .175)
        ramp = abs(speed-initial)/a
        delay = self.delay if ramp > 1e-8 and initial > 0 else 0.
        arrival = start + delay + ramp
        sx = station + delay*initial + .5*(speed+initial)*ramp
        brake = max(4., speed/(self.limits.acceleration_mps2*.99))
        if self.config.gate is None and self.config.enable_speed_coord:
            brake = max(brake, speed/.135)
        end = arrival + (self.mission.start_finish_s_m[1]-sx)/speed-brake/2
        stop = end+brake
        # A public handoff horizon can shorten the forecast contract; without
        # one we check occupancy all the way through the mission deadline.
        expiry = max(stop+self.config.dwell_s, self._required)
        if end <= arrival or expiry > self._expiry+1e-10:
            raise ValueError("recovery dwell would exceed coverage")
        return _Cruise(speed, arrival, sx, end, stop, min(expiry, self._expiry),
                       initial, ramp, delay)

    def _base_motion(self, p: Array, v: Array, start: float, cruise: _Cruise) -> MotionBuilder:
        builder = MotionBuilder(start, cruise.expiry, p, v)
        if cruise.ramp > 1e-9:
            builder.speed(cruise.start-cruise.ramp, cruise.start, (cruise.speed-cruise.initial)*self.tangent)
        builder.speed(cruise.end, cruise.arrival, -cruise.speed*self.tangent)
        return builder

    def _eligible(self, paths: tuple[Trajectory, ...], domain: Domain, search: _Search,
                  cell: str, arrival: float, *, signs: Signs = (), worlds: Signs = (0,),
                  split: float | None = None, residual: float = 0.,
                  refuge: Refuge | None = None, components: int = 0) -> _Plan | None:
        """Admit complete, terminally occupied references only, one per required future."""
        search.guard()
        if not paths or len(paths) != len(worlds):
            raise ValueError("missing required branch")
        if split is not None and any(not paths[0].same_prefix(path, split) for path in paths[1:]):
            raise ValueError("non-common branch prefix")
        if refuge is None:
            goal = self.frame.at(self.mission.start_finish_s_m[1])
            slots = self._nominal_en
            dwell = self.config.dwell_s
        else:
            goal = self.frame.at(refuge.station_m, refuge.lateral_m)
            incoming = paths[0].controls[0, 0]
            slots = incoming-incoming.mean(0)
            dwell = refuge.expiry_s-refuge.arrival_s
        checks = []
        entry, tail = None, None
        for world, path in zip(worlds, paths):
            search.guard()
            if path.expiry_s < self._required or path.expiry_s > self._expiry+1e-10:
                search.reject(cell, "incomplete exposure")
                return None
            if not terminal_dwell(path, arrival, slots, goal, dwell):
                search.reject(cell, "missing labelled dwell")
                return None
            if refuge is None:
                gate = self.config.gate
                if gate is not None:
                    if not gate_occupancy(path, *gate.window_s, self.origin, self.axes, gate.axial_m,
                                          world, gate.lateral_m):
                        search.reject(cell, "all-label gate")
                        return None
                    if np.min((path.at(arrival)-self.origin) @ self.tangent) < gate.axial_m[1]:
                        search.reject(cell, "gate tail")
                        return None
                portal = self.config.portal
                if portal is not None:
                    begin, end = passage_times(path, self.origin, self.tangent,
                                               portal.entrance_m, portal.exit_m)
                    if (begin < portal.window_s[0] or end > portal.window_s[1]
                            or (portal.duration_s is not None and end-begin > portal.duration_s)):
                        search.reject(cell, "portal occupancy")
                        return None
                    entry = begin if entry is None else min(entry, begin)
                    tail = end if tail is None else max(tail, end)
                    if portal.width_m is not None:
                        # Restrict each centre to its actual in-strip subarcs.
                        if not _strip_coverage(path, portal, self.origin, self.axes):
                            search.reject(cell, "eroded strip bound")
                            return None
            check = verify(path, domain, budget=search.guard)
            if not check.ok:
                search.reject(cell, f"{check.reason} on {check.interval_s}")
                return None
            checks.append(check)
        mode: Mode = "PROTECTED_WAIT" if refuge else "PASS_AND_RECOVER"
        return _Plan(mode, cell, paths, signs, tuple(checks), arrival, arrival+dwell, entry, tail,
                     split, worlds, residual, search.deadline, search.receipt, components)

    def _gate(self, now: float, p: Array, v: Array, station: float, lateral: float,
              speed: float, domain: Domain, search: _Search) -> None:
        """Solve the opposed gate as one nonanticipative policy, including the shared jets."""
        gate, tree = self.config.gate, search.tree
        begin, end = gate.window_s
        rate = self.limits.lateral_mps
        search.cells += 1
        if now >= begin:
            search.reject("gate", "entry already passed without a retained policy")
            return
        worlds = (tree.observed_sign,) if tree.observed_sign else (-1, 1)
        split = tree.required_split_s
        if len(worlds) > 1:
            # The root is an atom in the same fixed-domain problem. The
            # all-hull inequalities imply these bounds even for arbitrary F,Y.
            roots = tuple(Atom.point(i, now, lateral, source="root") for i in (0, 1))
            low = (*roots, Atom(0, begin, end, 0, gate.lateral_m, source="positive gate"))
            high = (*roots, Atom(1, begin, end, 0, -gate.lateral_m, source="negative gate"))
            r_star, _, _ = latest_split(0, self._expiry, rate, low, high)
            search.deadline = None if r_star is None else float(r_star)
            if r_star is not None:
                search.receipt = last_receipt_ns(r_star, self.mission.decision_period_ns,
                                                 self.config.delivery_ns)
            # At a shared point both opposite requirements apply. Include a
            # permitted silent history even if the nominal report would be early.
            distance = 2*max(0., begin-split)
            cut = family_cut(gate.lateral_m, -gate.lateral_m, rate, begin, begin,
                             distance_sup=distance, sources=("positive gate", "negative gate"),
                             cell="opposed gate, all layouts")
            if cut and self.config.enable_family_cuts:
                search.cuts.append(cut)
                return
            if r_star is None or split > float(r_star):
                search.reject("gate", "unsatisfied shared-history inequalities")
                return
            nodes = tree.leaves
            if len(nodes) != 2:
                search.reject("gate", "no-report continuation missing")
                return
            # Evaluate the actual tree at the first gate instant and include the root.
            fork = ObservationTree.build(now, begin, [(split, (-1, 1))])
            witness = select(0, fork.distances, rate,
                             [Bound(0, lateral), Bound(fork.leaves[1], gate.lateral_m)],
                             [Bound(0, lateral), Bound(fork.leaves[0], -gate.lateral_m)])
            if witness.path is None:
                search.reject("gate", "metric-tree conflict")
                return
        if split >= begin:
            search.reject("gate", "no time left for motion")
            return
        cruise = self._cruise(now, station, speed, self.nominal)
        if cruise.end < gate.recover_by_s:
            search.reject("gate", "insufficient recovery time")
            return
        paths = []
        for sign in worlds:
            height = sign * (gate.lateral_m + max(gate.clearance_m,
                                                   float(np.max(-sign*self.fleet.P0[:, 1]))+.01))
            if (abs(height-lateral)*1.875 > rate*(begin-split)
                    or abs(height-lateral)*10 > sqrt(3)*self.limits.lateral_acc_mps2*(begin-split)**2):
                search.reject("gate", "smooth gate motion unresolved")
                return
            builder = self._base_motion(p, v, now, cruise)
            builder.translate(split, begin, (height-lateral)*self.normal)
            builder.translate(end, gate.recover_by_s, -height*self.normal)
            paths.append(builder.build())
        search.words += 1
        plan = self._eligible(tuple(paths), domain, search, "opposed gate", cruise.arrival,
                              worlds=worlds, split=split)
        if plan:
            search.consider(plan)

    def _local_tubes(self, tracks: tuple[Tube, ...]) -> tuple[Tube, ...]:
        """Transform support functions to the fixed reach, with interval rotation for boxes."""
        local: list[Tube] = []
        for tr in tracks:
            if isinstance(tr, DiskTube):
                local.append(replace(tr, position=(tr.position-self.origin) @ self.axes,
                                     velocity=tr.velocity @ self.axes))
            else:
                c = (tr.intercept.mean(0)-self.origin) @ self.axes
                v = tr.slope.mean(0) @ self.axes
                r = (tr.intercept[1]-tr.intercept[0]) @ np.abs(self.axes)/2
                dr = (tr.slope[1]-tr.slope[0]) @ np.abs(self.axes)/2
                local.append(replace(tr, intercept=np.stack((c-r, c+r)), slope=np.stack((v-dr, v+dr))))
        return tuple(local)

    def _wait(self, now: float, p: Array, v: Array, station: float, lateral: float,
              speed: float, domain: Domain, search: _Search) -> None:
        """Search protected finite stops from the same incoming state as the pass cells."""
        if self._expiry < self._required or self._expiry <= now:
            search.reject("wait", "expiry precedes required exposure")
            return
        slots = (p-p.mean(0)) @ self.axes
        local = self._local_tubes(domain.tracks)
        brake = max(4., speed/(self.limits.acceleration_mps2*.99))
        if not speed:
            durations = (0.,)
        elif self.mission.start_finish_s_m[1]-station <= .25 and speed <= .30:
            durations = (max(1., speed/(self.limits.acceleration_mps2*.95)),)
        elif self.config.wait_brake_s is not None:
            durations = (self.config.wait_brake_s,)
        elif self.config.gate is not None:
            durations = (brake,)
        else:
            durations = tuple(dict.fromkeys((max(brake, 20.), max(brake, 12.), brake)))
        for h in durations:
            search.guard()
            arrival, stop = now+h, station+.5*speed*h
            name = f"brake {h:g}s"
            search.cells += 1
            if arrival >= self._expiry or (h and speed/h > self.limits.acceleration_mps2):
                search.reject(name, "insufficient brake horizon")
                continue
            if self.config.gate is not None and stop+slots[:, 0].max() >= self.config.gate.axial_m[0]:
                search.reject(name, "brake reaches the gate")
                continue
            if self.config.portal and stop+slots[:, 0].max() >= self.config.portal.entrance_m:
                search.reject(name, "brake reaches the portal")
                continue
            if self.banks is not None and h > 0:
                band = centroid_band(stop, slots, domain.bank_m, self.banks)
                sites = refuge_sites(stop, slots, band, domain.contact_m, local, arrival, self._expiry,
                                     self._required, bank_refuge=self.config.enable_bank_refuge)
                # A short terminal brake may not have enough lateral acceleration
                # to recentre. Also test braking in the present lane, under the
                # same approach and whole-occupation checks as any other refuge.
                if (self.config.enable_bank_refuge and abs(lateral) > 1.e-10
                        and band[0] <= lateral <= band[1]
                        and all(abs(site.lateral_m-lateral) > 1.e-10 for site in sites)):
                    reserve = min(lateral-band[0], band[1]-lateral)
                    sites += (Refuge(stop, lateral, arrival, self._expiry,
                                     1 if lateral > 0 else -1, float(reserve)),)
            else:
                sites = (Refuge(stop, lateral if not h else 0., arrival, self._expiry, 0, 0.),)
            if not sites:
                search.reject(name, "no refuge fits")
            for site in sites:
                search.guard()
                delta = site.lateral_m-lateral
                if ((not h and abs(delta) > 1e-10)
                        or (h and abs(delta)*1.875 > self.limits.lateral_mps*h)):
                    search.reject(name, "refuge approach rate")
                    continue
                if site.side == 0 and local and not _hold_clear(
                        slots+np.array([stop, site.lateral_m]), local, domain.contact_m,
                        arrival, self._expiry):
                    search.reject(name, "unprotected centreline occupancy")
                    continue
                builder = MotionBuilder(now, self._expiry, p, v)
                if h:
                    builder.speed(now, arrival, -speed*self.tangent)
                    if abs(delta) > 1e-10:
                        builder.translate(now, arrival, delta*self.normal)
                path = builder.build()
                check = self._eligible((path,), domain, search, name, arrival, refuge=site,
                                       signs=(site.side,), residual=float(norm(self.fleet.fit(p).Z).max()))
                if check:
                    search.consider(check)
            if search.best is not None and not local:
                break

    def _strip_cut(self, domain: Domain, search: _Search) -> bool:
        portal = self.config.portal
        if (not self.config.enable_family_cuts or portal is None or self._arms is None
                or portal.width_m is None or portal.axial_speed_mps is None):
            return False
        duration = portal.window_s[1]-portal.window_s[0]
        if portal.duration_s:
            duration = min(duration, portal.duration_s)
        try:
            bound = self.strip_window(portal.width_m, portal.exit_m-portal.entrance_m,
                                      float(domain.peer_m.min()), portal.axial_speed_mps, duration)
        except ValueError:
            return False  # T4 does not cover this family.
        if bound.entry_s is not None:
            return False
        cut = family_cut(bound.span_m+portal.exit_m-portal.entrance_m, 0., portal.axial_speed_mps,
                         duration, 0., sources=("required axial travel", "opening"),
                         cell="affine V" if bound.affine else "unrestricted strip")
        if cut:
            search.cells += 1
            search.cuts.append(cut)
            return True
        return False

    def _shapes(self, domain: Domain) -> Iterable[_Shape]:
        """A finite atlas of joint map and null-space coordinates, with no N-specific logic."""
        f, cfg = self.fleet, self.config
        yield _Shape("nominal", f.P0)
        if cfg.enable_rotation:
            for deg in cfg.angles_deg:
                if deg:
                    theta = deg*pi/180
                    yield _Shape(f"rotation {deg:g}", f.P0 @ rotation(theta).T, theta)
        if not cfg.enable_deformation:
            return
        # In a compressed reach, stretch any existing distinct station gaps.
        # Also try opposite signs of affine shear. Every transition is swept.
        x, y = f.P0.T
        floor = float(domain.peer_m.max())
        for compression in (.38, .16):
            for shear in (0., 1., -1.):
                main = x+shear*y
                dx, dy = np.abs(main[f.i]-main[f.j]), compression*np.abs(y[f.i]-y[f.j])
                need = np.sqrt(np.maximum(0., (domain.peer_m+.025)**2-dy**2))
                if np.any((dx < 1e-8) & (need > 0)):
                    continue
                stretch = max(1., float(np.max(need/np.maximum(dx, 1e-8))))
                if stretch > 3.5:
                    continue
                F = np.array([[stretch, stretch*shear], [0., compression]])
                yield _Shape(f"affine {shear:g}/{compression:g}", f.compose(np.zeros(2), F),
                             staged=True)
        # A station-ordered deployment first increases deficient axial gaps,
        # then changes lateral spacing. Resolve the physical rows into F and Y.
        axial = (np.arange(f.n)-(f.n-1)/2)*(floor+.035)
        for width in (.46, .20):
            target = np.column_stack((axial, width*y/max(float(abs(y).max()), 1.e-9)))
            fit = f.fit(target)
            residual = float(norm(fit.Z).max())
            if not cfg.enable_nonaffine_residual and residual > 1.e-10:
                continue
            if cfg.max_residual_m is not None and residual > cfg.max_residual_m:
                continue
            if not cfg.enable_rotation and abs(fit.F[1, 0]) > 1e-9:
                continue
            yield _Shape(f"labelled {width:g}", f.compose(np.zeros(2), fit.F, fit.Y if cfg.enable_nonaffine_residual else None),
                         residual=residual, staged=True)

    def _add_shape(self, builder: MotionBuilder, shape: _Shape, cruise: _Cruise,
                   before: float, after: float, incoming: Array) -> None:
        """Deploy, leave the chosen map fixed through all overlaps, recover in reverse."""
        p0 = self.fleet.P0
        initial = (incoming-incoming.mean(0)) @ self.axes
        if np.max(np.abs(initial-p0)) > 1e-8:
            raise ValueError("missing captured nominal prefix")
        if shape.name == "nominal":
            return
        pre, post = before-cruise.start, cruise.end-after
        if min(pre, post) < 1.:
            raise ValueError("no shape transition interval")
        if shape.angle:
            duration = min(pre, post, max(12., 18.*abs(shape.angle)/(pi*40/180)))
            builder.rotate(cruise.start, cruise.start+duration, self._nominal_en, shape.angle)
            builder.rotate(cruise.end-duration, cruise.end, shape.rows @ self.axes.T, -shape.angle)
        else:
            delta = shape.rows-p0
            changes = (delta[:, :1]*self.tangent, delta[:, 1:]*self.normal)
            # The two smooth intervals may overlap. The axial component
            # leads compression, and is the last to return on deployment.
            for d, (a, b) in zip(changes, ((0., .90), (.30, 1.))):
                if np.abs(d).max() < 1e-12:
                    continue
                builder.translate(cruise.start+pre*a, cruise.start+pre*b, d)
                builder.translate(cruise.end-post*b, cruise.end-post*a, -d)

    def _encounters(self, shape: _Shape, cruise: _Cruise, domain: Domain,
                    search: _Search) -> tuple[tuple[Overlap, ...], list[tuple[int, int]]]:
        cfg = self.config
        tracks = list(domain.tracks)
        for i, hole in enumerate(domain.holes):
            # A containing rectangle is useful for construction only. Exclusions
            # against a more conservative proxy cannot delete a physical family.
            tracks.append(RectangleTube(f"static[{i}]", np.stack((hole.min(0), hole.max(0))),
                                        np.zeros((2, 2)), cruise.start, 1.e-12))
        caps = encounter_caps(self.ids, shape.rows, cruise.station, cruise.speed, cruise.start,
                              cruise.end, self.origin, self.axes, domain.contact_m, tracks)
        if not caps:
            return caps, []
        search.signs += len(caps)
        times = np.array([c.peak_s for c in caps])
        low = np.full(len(caps), (self._outer[:, 1].min()+domain.bank_m-shape.rows[:, 1]).max())
        high = np.full(len(caps), (self._outer[:, 1].max()-domain.bank_m-shape.rows[:, 1]).min())
        if self.banks is not None:
            low, high = centroid_band(cruise.station_at(times), shape.rows, domain.bank_m, self.banks)
        cuts = side_conflicts(caps, low, high, self.limits.lateral_mps,
                              f"{shape.name} at {cruise.speed:g} m/s")
        clauses = [c.guards for c in cuts]
        if cfg.enable_family_cuts:
            valid = not domain.holes and all(isinstance(tr, DiskTube) for tr in tracks)
            if valid:
                search.cuts.extend(cuts)
            if valid and shape.angle and self.banks is not None:
                # Grow a local, nonzero family only when a simultaneous
                # fixed-map contradiction is already present.
                by_id = {t.track_id: t for t in tracks}
                for c in cuts:
                    if all(c.guards):
                        continue
                    guard = c.guards[0] or c.guards[1]
                    cap = caps[abs(guard)-1]
                    tr = by_id[cap.track_id]
                    t, sign = cap.peak_s, (1 if guard > 0 else -1)
                    i = self.ids.index(cap.member_id)
                    j = int(np.argmax(sign*shape.rows[:, 1]+domain.bank_m))
                    wide = orientation_cut(
                        shape.rows, cruise.station_at(t), t, self.banks[int(sign > 0)], domain.bank_m,
                        (tr.center(t)-self.origin) @ self.axes,
                        domain.contact_m+tr.radius_m+tr.uncertainty(t), angle_radius_rad=pi/90,
                        scale_radius=.001, residual_radius_m=.001, station_radius_m=.001,
                        track_slot=i, bank_slot=j, sign=sign, ids=self.ids, track_id=cap.track_id,
                        cell=f"{shape.name} ±2 deg, ±.001 scale/row/station", guard=guard)
                    if wide:
                        search.cuts.append(wide)
        return caps, clauses

    def _shape_window(self, cruise: _Cruise, shape: _Shape, caps: Sequence[Overlap],
                      domain: Domain) -> tuple[float, float]:
        """Fixed-map interval covering chart bottlenecks and all contact components."""
        before = min((a.begin_s for a in caps), default=cruise.end)
        after = max((a.end_s for a in caps), default=cruise.start)
        if self.banks is not None:
            low, high = self.banks
            critical = np.r_[low[low[:, 1] > low[:, 1].min()+1e-9, 0],
                             high[high[:, 1] < high[:, 1].max()-1e-9, 0]]
            if len(critical):
                x = shape.rows[:, 0]
                extra = float(domain.bank_m.max())
                before = min(before, cruise.start+(critical.min()-x.max()-extra
                                                   - cruise.station)/cruise.speed)
                after = max(after, cruise.start+(critical.max()-x.min()+extra
                                                 - cruise.station)/cruise.speed)
        if before > after:
            before = after = (cruise.start+cruise.end)/2
        return before, after

    def _bank_cut(self, cruise: _Cruise, shape: _Shape, domain: Domain,
                  before: float, after: float, cell: str) -> Cut | None:
        """T1 on the portion of this cell with its map fixed, for every lateral shift."""
        if self.banks is None or not self.config.enable_family_cuts:
            return None
        start, end = max(before, cruise.start), min(after, cruise.end)
        if end <= start:
            return None
        # The midpoint and bank vertices are witnesses, never an inner test.
        # A strictly empty band at any of them excludes every side word.
        x = np.concatenate((self.banks[0][:, 0], self.banks[1][:, 0]))
        x = x[(x > cruise.station_at(start)) & (x < cruise.station_at(end))]
        if not len(x):
            return None
        x = np.unique(np.append(x, cruise.station_at((start+end)/2)))
        low, high = centroid_band(x, shape.rows, domain.bank_m, self.banks)
        i = int(np.argmax(low-high))
        if not np.isfinite((low[i], high[i])).all():
            return None
        t = float(cruise.start+(x[i]-cruise.station)/cruise.speed)
        return family_cut(float(low[i]), float(high[i]), self.limits.lateral_mps, t, t,
                          sources=("eroded lower bank", "eroded upper bank"), cell=cell)

    def _captured_pass(self, now: float, p: Array, v: Array, station: float,
                       speed: float, domain: Domain, search: _Search) -> None:
        """Keep an incoming, already formed layout through the last eroded plane.

        A preformed stagger can clear a short opening with no time to deploy a
        new map. Hold its measured F,Y and recover the original labels downstream.
        The free-staging T4 calculation never waives the rest of the mission.
        """
        cfg, portal = self.config, self.config.portal
        offsets = (p-p.mean(0)) @ self.axes
        if speed <= 0 or np.max(np.abs(offsets-self.fleet.P0)) < 1e-9:
            return
        fit = self.fleet.fit(offsets)
        residual = float(norm(fit.Z).max())
        axial = (p-self.origin) @ self.tangent
        hold = self.delay
        if portal is not None:
            hold = max(hold, float((portal.exit_m-axial.min())/speed))
        if hold+now >= self._expiry:
            search.reject("captured layout", "no downstream interval")
            return
        # Leave room for individual velocity changes after passing a speed-limited strip.
        cap = min(self.limits.speed_mps, domain.axial_cap_mps or inf)
        transit = min(speed, .52*cap) if cfg.enable_speed_coord else speed
        s = station+speed*hold
        target = self._nominal_en + self.frame.at(self.mission.start_finish_s_m[1])
        delta = (target-p) @ self.axes
        delta[:, 0] -= self.mission.start_finish_s_m[1]-station
        for first in (1, 0):
            search.guard()
            name = "captured layout, " + ("lateral" if first else "axial") + " recovery first"
            search.cells += 1
            try:
                cruise = self._cruise(now+hold, s, speed, transit)
                builder = self._base_motion(p, v, now, cruise)
                mid = (cruise.start+cruise.end)/2
                if cfg.enable_deformation:
                    for k, left, right in ((first, cruise.start, mid), (1-first, mid, cruise.end)):
                        builder.translate(left, right, delta[:, k, None]*self.axes[:, k])
                elif cfg.enable_rotation:
                    angle = atan2(fit.F[1, 0], fit.F[0, 0])
                    builder.rotate(cruise.start, cruise.end, offsets @ self.axes.T, -angle)
                    builder.translate(cruise.start, cruise.end, delta[:, 1].mean()*self.normal)
                else:
                    return
                search.words += 1
                plan = self._eligible((builder.build(),), domain, search, name, cruise.arrival,
                                      residual=residual)
                if plan is not None:
                    search.consider(plan)
                    return
            except ValueError as exc:
                search.reject(name, str(exc))

    def _lateral(self, builder: MotionBuilder, cruise: _Cruise, shape: _Shape,
                 caps: Sequence[Overlap], signs: Signs, domain: Domain, lateral: float) -> None:
        """Cone-compatible plateau bands and C1/C2 transitions, in chronological order."""
        groups: list[list[tuple[Overlap, int]]] = []
        last = -inf
        for cap, sign in sorted(zip(caps, signs), key=lambda pair: pair[0].begin_s):
            if cap.begin_s > last:
                groups.append([])
            groups[-1].append((cap, sign))
            last = max(last, cap.end_s)
        current, y = cruise.start, lateral
        rate = self.limits.lateral_mps
        acc = min(self.limits.acceleration_mps2, self.limits.lateral_acc_mps2)*(1-1e-7)
        # Consecutive arrivals on the same chosen side may share one
        # plateau. For a long group, transition times are limited by every
        # earlier/later cap, not by the union of their support intervals.
        if len(set(signs)) == 1:
            groups = [list(zip(caps, signs))]
        if shape.staged:
            acc *= .50
        for group in groups:
            low = max((a.north_m for a, s in group if s > 0), default=-inf)
            high = min((a.south_m for a, s in group if s < 0), default=inf)
            begin = min(a.begin_s for a, _ in group)
            end = max(a.end_s for a, _ in group)
            reserve = .01 if self.config.epsilon_v_mps == 0 else .055
            if low > high:
                raise ValueError("common plateau unresolved")
            reserve = min(reserve, (high-low)/2)
            target = float(np.clip(0., low+reserve, high-reserve))
            if len(group) > 1 and len(set(signs)) == 1 and abs(target) > 1e-8 and abs(y) < 1e-9:
                demand = np.array([a.north_m if s > 0 else -a.south_m for a, s in group])
                peak = np.argmax(demand)
                # The highest-demand plateau need only span the active caps
                # with comparable demand. The full verifier tests the others.
                important = [a for (a, _), value in zip(group, demand)
                             if value >= max(0., .8*demand[peak])]
                if important and len(important) < len(group):
                    begin = min(a.begin_s for a in important)
                    end = max(a.end_s for a in important)
            # Near a finite throat the complete flat plateau can start too
            # early. Finish a smooth speed ramp over the critical cap instead.
            tight = False
            if self.banks is not None:
                center_times = np.array([begin, end, *(a.peak_s for a, _ in group)])
                lo, hi = centroid_band(cruise.station_at(center_times), shape.rows,
                                       domain.bank_m, self.banks)
                tight = bool(np.any(target < lo) or np.any(target > hi))
            if tight and abs(target-y) > .2:
                sign = 1 if target > y else -1
                toward = [(a.north_m if sign > 0 else -a.south_m, a)
                          for a, s in group if s == sign]
                if not toward:
                    raise ValueError("no inward cap")
                demand, active = max(toward, key=lambda item: item[0])
                target = sign*(demand+max(.027, reserve))
                velocity = min(rate*.855, sqrt(abs(target-y)*acc/1.6))
                ramp = max(3., 1.5*velocity/(.95*acc))
                finish = active.peak_s+min(.675, .23*ramp)
                duration = abs(target-y)/velocity+ramp
                start = finish-duration
                if start < current or duration < 2*ramp or finish > end:
                    raise ValueError("unavailable tapered approach")
                builder.speed(start, start+ramp, sign*velocity*self.normal, smooth=True)
                builder.speed(finish-ramp, finish, -sign*velocity*self.normal, smooth=True)
            else:
                builder.lateral(current, begin, target-y, self.normal, rate, acc)
            current, y = end, target
        if abs(y) > 1e-12:
            builder.lateral(current, cruise.end, -y, self.normal, rate, acc)

    def _pass(self, now: float, p: Array, v: Array, station: float, lateral: float,
              speed: float, domain: Domain, search: _Search) -> None:
        """Search joint speed/map/sign cells. Keep unsolved alternatives open."""
        cfg = self.config
        if self._strip_cut(domain, search):
            return
        if np.max(np.abs(p-p.mean(0)-self._nominal_en)) > 1e-8:
            self._captured_pass(now, p, v, station, speed, domain, search)
            return
        speeds = [self.nominal]
        if cfg.enable_speed_coord:
            speeds.extend((.80*self.nominal, min(self.limits.speed_mps*.97, 1.2*self.nominal)))
        trials = 0
        shapes = tuple(self._shapes(domain))
        speeds = tuple(dict.fromkeys(speeds))
        compact = [z for z in shapes if z.staged]
        # Couple speed alternatives to the promising geometry first. A
        # rotation-only sweep must not consume all trials before any change
        # in the station clock or any residual coordinate has been tried.
        priority = [(shapes[0], speeds[0])]
        if compact and (domain.tracks or domain.holes or len(self._outer) > 4):
            narrow = min(compact, key=lambda z: (np.max(abs(z.rows[:, 0])),
                                                 np.max(abs(z.rows[:, 1]))))
            focus = min(compact, key=lambda z: (np.max(abs(z.rows[:, 1])) +
                                                 .20*np.max(abs(z.rows[:, 0]))))
            priority.extend((z, u) for u in speeds for z in (focus, narrow))
            # Opposite shears change which labelled hull meets a track first.
            # Try both compact orientations before spending the remaining
            # trials on the rotation sweep in a sequence of encounters.
            if len(domain.tracks) > 1:
                priority.extend((z, speeds[0]) for z in sorted(
                    compact, key=lambda z: float(np.ptp(z.rows[:, 1]))))
        priority.extend((z, u) for u in speeds for z in shapes)
        visited = set()
        cruises: dict[float, _Cruise | None] = {}
        for shape, u in priority:
            if (shape.name, u) in visited:
                continue
            visited.add((shape.name, u))
            search.guard()
            if u not in cruises:
                try:
                    cruises[u] = self._cruise(now, station, speed, u)
                except ValueError as exc:
                    search.reject(f"speed {u:g}", str(exc))
                    cruises[u] = None
            cruise = cruises[u]
            if cruise is None:
                continue
            search.guard()
            if trials >= cfg.max_trials:
                search.exhausted = True
                search.open_cells += 1
                return
            search.cells += 1
            cell = f"{shape.name} at {u:g} m/s"
            if np.any(self.fleet.distances(shape.rows) < domain.peer_m):
                search.reject(cell, "target pair")
                continue
            caps, clauses = self._encounters(shape, cruise, domain, search)
            before, after = self._shape_window(cruise, shape, caps, domain)
            cut = self._bank_cut(cruise, shape, domain, before, after, cell)
            if cut is not None:
                search.cuts.append(cut)
                continue
            words_before = search.words
            for word_no, signs in enumerate(_ordered_words(len(caps), clauses)):
                if word_no >= cfg.max_words or trials >= cfg.max_trials:
                    search.exhausted = True
                    search.open_cells += 1
                    break
                search.guard()
                search.words += 1
                trials += 1
                try:
                    builder = self._base_motion(p, v, now, cruise)
                    self._add_shape(builder, shape, cruise, before, after, p)
                    self._lateral(builder, cruise, shape, caps, signs, domain, lateral)
                    path = builder.build()
                    plan = self._eligible((path,), domain, search, cell, cruise.arrival,
                                          signs=signs, residual=shape.residual,
                                          components=len(caps))
                    if plan is not None:
                        search.consider(plan)
                except ValueError as exc:
                    search.reject(cell, str(exc))
            if search.words == words_before:
                search.rejected.append(f"{cell} (fixed-schedule side contradiction)")
                continue
            # Continue to alternative families only if this rank has no
            # admissible policy. Within a rank compare every admitted word.
            if search.best is not None:
                search.open_cells += len(shapes)*len(speeds)-len(visited)
                return

    def _recheck(self, now: float, fix: NavigationFix, domain: Domain,
                 search: _Search) -> _Plan | None:
        """Retain only covered states, compatible histories, and time-aligned supports."""
        prior = self._prior
        if prior is None or now >= prior.paths[0].expiry_s:
            return None
        search.rechecked = True
        search.deadline, search.receipt = prior.deadline, prior.last_rx
        search.signs = prior.components
        indices = list(range(len(prior.paths)))
        if len(indices) > 1:
            sign = self._received_sign
            if sign:
                if sign not in prior.worlds or now+self.delay > prior.split+1e-9:
                    search.reject(prior.cell, "branch unavailable at delivery")
                    return None
                indices = [prior.worlds.index(sign)]
            elif now+self.delay+self.period > prior.split+1.e-9:
                search.reject(prior.cell, "commitment straddles unknown report")
                return None
        paths = tuple(prior.paths[k] for k in indices)
        h = min(self.delay, paths[0].expiry_s-now)
        position, delivery = paths[0].at([now, now+h])
        velocity = paths[0].at(now, 1)
        if (norm(position-fix.position).max() > self.config.tracking_error_m+1e-9
                or norm(velocity-fix.velocity).max() > self.config.tracking_speed_error_mps+1e-9):
            search.reject(prior.cell, "lost tracking envelope")
            return None
        if (self.config.tracking_error_m > 0
                and norm(fix.position+h*fix.velocity-delivery).max() > self.config.tracking_error_m+1e-9):
            search.reject(prior.cell, "lost tracking envelope before delivery")
            return None
        # Fixed chart and static clearances have already been swept. A new
        # contact or any enlargement is checked over the entire remaining tape.
        checks = []
        for i in indices:
            path, check = prior.paths[i], prior.checks[i]
            if not _contained_support(domain.tracks, self._initial_support, now, path.expiry_s):
                suffix = path.restrict(now)
                check = verify(suffix, domain, budget=search.guard)
                if not check.ok:
                    search.reject(prior.cell, f"updated support ({check.reason})")
                    return None
            checks.append(check)
        return replace(prior, paths=paths, checks=tuple(checks),
                       worlds=tuple(prior.worlds[k] for k in indices))

    def _proposal(self, plan: _Plan, now: float, fix: NavigationFix) -> Array:
        path = plan.paths[0]
        t = np.array([now, now+self.delay, now+self.delay+self.period])
        if plan.arrival <= now:
            return np.zeros_like(fix.position)
        if len(plan.paths) > 1:
            if t[-1] > plan.split+1e-9:
                raise ValueError("unavailable branch inside committed command")
            t = np.minimum(t, plan.split)
        if t[-1] > path.expiry_s+1.e-10:
            raise ValueError("coverage ends inside the committed command")
        ref = path.at(t)
        command = velocity_proposal(ref, fix.position, self.period, self.cap)
        if not np.isfinite(command).all():
            raise ValueError("nonfinite projected action")
        return command

    def _decide(self, obs: SensorObservation, search: _Search) -> tuple[FormationCommand, str]:
        m = self.mission
        if self.config != self._profile:
            raise ValueError("configuration changed during a session")
        if (not integer(obs.decision_index) or not integer(obs.at_ns)
                or obs.decision_index*m.decision_period_ns != obs.at_ns
                or (self._last_index is not None and obs.decision_index != self._last_index+1)):
            raise ValueError("decision index or cutoff regression")
        now = obs.at_ns/NS
        if now >= self._expiry or self._expiry < self._required:
            raise ValueError("expired or insufficient forecast")
        fix = self._seen.accept(obs, self.ids)
        self._current_fix = fix
        self._last_index = obs.decision_index
        domain = self._domain(fix, obs.at_ns)
        self._current_domain = domain
        self._check_capture(fix, domain)
        search.guard()
        gate = self.config.gate
        if gate is not None and (self._prior is None or self._prior.mode != "PROTECTED_WAIT"):
            search.tree = ObservationTree.from_reports(
                obs, self._expiry, self.normal, m.decision_period_ns, self.config.delivery_ns,
                None if gate.report_s is None else round(gate.report_s*NS),
                guaranteed=gate.guaranteed, branching=self.config.enable_causal_branching,
                velocity_error=self.config.epsilon_v_mps, received_sign=self._received_sign)
            self._received_sign = search.tree.observed_sign
        else:
            search.tree = ObservationTree.build(now, self._expiry, ())
        search.best = self._recheck(now, fix, domain, search)
        if search.best is None:
            p, v, s, b, speed = self._reference_state(fix)
            try:
                if not self.frame.straight:
                    self._bend(now, p, v, domain, search)
                elif gate is not None:
                    self._gate(now, p, v, s, b, speed, domain, search)
                else:
                    self._pass(now, p, v, s, b, speed, domain, search)
            except ValueError as exc:
                search.reject("pass", str(exc))
            if search.best is None and self.frame.straight:
                self._wait(now, p, v, s, b, speed, domain, search)
        if search.best is None:
            raise ValueError("no verified continuation")
        return self._issue(obs, search.best, fix, domain)

    def _issue(self, obs: SensorObservation, plan: _Plan, fix: NavigationFix,
               domain: Domain) -> tuple[FormationCommand, str]:
        v = self._proposal(plan, obs.at_ns/NS, fix)
        if self._speed is None:
            trim = np.minimum(norm(fix.velocity), self.cap)
            self._speed = np.column_stack((trim, trim))
        envelope = speed_envelope(self._speed, norm(v), self.cap)
        # The execution assumption must cover the old action until the next
        # delivery. Check measured and committed velocities, not FC telemetry.
        p, reference = fix.position, plan.paths[0]
        now = obs.at_ns/NS
        h = min(self.delay, reference.expiry_s-now)
        at_delivery = reference.at(now+h)
        allowance = self.config.tracking_error_m
        if allowance > 0 and norm(p+h*fix.velocity-at_delivery).max() > allowance+1e-9:
            raise ValueError("committed delivery interval outside tracking support")
        if np.any(norm(v) > self.cap+1.e-10):
            raise ValueError("projected speed exceeds cap")
        self._speed = envelope
        self._prior = plan
        self._initial_support = {tr.track_id: tr for tr in domain.tracks}
        batch = self._command_type(obs.decision_index, self.mission.member_ids, _rows(v[self._wire]), False)
        self._commands.append(batch)
        self._commands = self._commands[-2:]
        return batch, "continuous reference verified"

    def decide(self, obs: SensorObservation) -> FormationCommand:
        """One immutable decision. See last_audit for cuts, assumptions, expiry and timing."""
        if self.mission is None:
            raise RuntimeError("reset(mission) is required before deciding")
        started = perf_counter_ns()
        limit = int(self.config.budget_ms*1.e6)
        search = _Search(started, started+max(0, limit-1_500_000))
        self._current_fix: NavigationFix | None = None
        self._current_domain: Domain | None = None
        index = getattr(obs, "decision_index", 0)
        index = index if integer(index) else 0
        cutoff = getattr(obs, "at_ns", 0)
        cutoff = cutoff if integer(cutoff) else 0
        stop = self._command_type(index, self.mission.member_ids, ((0., 0.),)*self.fleet.n, True)
        batch, reason = stop, ""
        self._digest.update(repr(obs).encode())
        try:
            batch, reason = self._decide(obs, search)
        except TimeoutError:
            search.exhausted = True
            search.open_cells += 1
            reason = "search budget exhausted"
            if search.best is not None and perf_counter_ns()-started < limit:
                try:
                    batch, reason = self._issue(obs, search.best, self._current_fix, self._current_domain)
                except ValueError as exc:
                    reason = str(exc)
        except (ValueError, TypeError, AttributeError, OverflowError, FloatingPointError) as exc:
            reason = str(exc)
        wall = perf_counter_ns() - started
        missed = wall >= limit
        if missed:
            batch, reason = stop, "hard deadline missed"
        if batch.request_stop:
            self._prior = None
            self._commands.clear()
            self._speed = None
        plan = self._prior
        tree = search.tree
        checks = plan.checks if plan else ()
        self.last_audit = AuditRecord(
            decision_index=index, at_ns=cutoff, mode=plan.mode if plan else "UNRESOLVED_STOP",
            reason=reason, input_digest=self._digest.hexdigest(),
            lease_until_ns=min(cutoff+self.mission.decision_period_ns, self.mission.deadline_ns),
            wall_ms=wall*1.e-6, cell_count=search.cells, side_count=search.signs,
            tested_words=search.words, cuts=tuple(search.cuts), rejections=tuple(search.rejected),
            deadline_s=search.deadline, last_receipt_ns=search.receipt,
            effective_split_s=plan.split if plan and plan.split is not None else (
                tree.required_split_s if tree else None),
            no_report=bool(tree and tree.no_report), branch_count=len(plan.paths) if plan else 0,
            selected_cell=plan.cell if plan else "", sides=plan.signs if plan else (),
            hold_from_s=plan.arrival if plan and plan.mode == "PROTECTED_WAIT" else None,
            expiry_s=plan.paths[0].expiry_s if plan else None,
            completion_s=plan.completion if plan else None, arrival_s=plan.arrival if plan else None,
            first_entry_s=plan.entry if plan else None, tail_exit_s=plan.tail if plan else None,
            worst_bank_m=min((c.bank_m for c in checks), default=None),
            worst_peer_m=min((c.peer_m for c in checks), default=None),
            worst_traffic_m=min((c.traffic_m for c in checks if isfinite(c.traffic_m)), default=None),
            max_residual_m=plan.residual if plan else 0.,
            ages_ns=self._current_fix.ages_ns if self._current_fix else (),
            tracks=self._current_domain.tracks if self._current_domain else (),
            speed_envelope_mps=_rows(self._speed[self._wire]) if self._speed is not None else (),
            rechecked=search.rechecked, timed_out=missed or reason == "search budget exhausted",
            open_cells=search.open_cells, search_exhausted=search.exhausted,
            committed_until_s=min((cutoff+self.config.delivery_ns+self.mission.decision_period_ns)/NS,
                                  plan.paths[0].expiry_s) if plan else None,
            reference_member_ids=self.ids,
            evidence="continuous_reference" if plan else "unresolved",
            condition=("Requires public forecast containment and tracking bounds through brake, "
                       "service delays and hold. No assertion of physical rest."),
            reference=plan.paths if plan else ())
        self.audit_log.append(self.last_audit)
        return batch

    def _bend(self, now: float, p: Array, v: Array, domain: Domain, search: _Search) -> None:
        """Full planar trial for a polyline. Do not use straight-reach sign exclusions."""
        if self.config.portal is not None or self.config.gate is not None:
            search.reject("bend", "requires a unique local gate frame")
            return
        f = self.frame
        start = float(f.project(p.mean(0))[0])
        finish = self.mission.start_finish_s_m[1]
        stations = np.r_[start, f.arc[(f.arc > start) & (f.arc < finish)], finish]
        centers = f.at(stations)
        segments = np.diff(centers, axis=0)
        lengths = norm(segments)
        if np.any(lengths <= 1e-7):
            raise ValueError("ambiguous curved reach")
        units = segments/lengths[:, None]
        tangent = np.vstack((units[0], units[1:]+units[:-1], units[-1]))
        tangent /= norm(tangent)[:, None]
        offsets = (tangent[:, None]*self.fleet.P0[:, 0, None]
                   + np.column_stack((-tangent[:, 1], tangent[:, 0]))[:, None]*self.fleet.P0[:, 1, None])
        goal = centers[-1]+offsets[-1]
        for rate in (self.nominal, self.nominal*.75) if self.config.enable_speed_coord else (self.nominal,):
            search.guard()
            search.cells += 1
            durations = lengths/rate
            durations[-1] += max(2., rate/self.limits.acceleration_mps2*.5)
            knots = now+np.r_[0., np.cumsum(durations)]
            arrival = float(knots[-1])
            if arrival+self.config.dwell_s > self._expiry:
                search.reject("bend", "recovery horizon")
                continue
            rows = centers[:, None]+offsets
            rows[0] = p
            jets = np.broadcast_to(tangent[:, None]*rate, rows.shape).copy()
            jets[0], jets[-1] = v, 0.
            path = Trajectory.from_jets(np.r_[knots, self._expiry],
                                        np.concatenate((rows, goal[None])),
                                        np.concatenate((jets, np.zeros_like(goal)[None])))
            check = verify(path, domain, budget=search.guard)
            if check.ok and terminal_dwell(path, arrival, offsets[-1], centers[-1], self.config.dwell_s):
                search.consider(_Plan("PASS_AND_RECOVER", "planar bend", (path,), (), (check,),
                                      arrival, arrival+self.config.dwell_s))
                return
            search.reject("bend", check.reason or "labelled dwell")


def _strip_coverage(path: Trajectory, portal: Portal, origin: Array, axes: Array) -> bool:
    """Check the full transverse section for each label while its centre occupies a strip."""
    controls = (path.controls-origin) @ axes
    for hull in range(controls.shape[2]):
        p = controls[:, :, hull]
        for _ in range(12):
            possible = ((p[..., 0].max(1) >= portal.entrance_m)
                        & (p[..., 0].min(1) <= portal.exit_m))
            check = possible & (np.abs(p[..., 1]).max(1) > portal.width_m/2)
            if not check.any():
                break
            a = p[check]
            left, right = [a[:, 0]], [a[:, -1]]
            for _ in range(5):
                a = (a[:, :-1]+a[:, 1:])/2
                left.append(a[:, 0])
                right.append(a[:, -1])
            p = np.concatenate((np.stack(left, axis=1), np.stack(right[::-1], axis=1)))
        else:
            return False
    return True


def _hold_clear(p: Array, tracks: tuple[Tube, ...], contact: Array,
                arrival: float, expiry: float) -> bool:
    """Fast negative test at each stationary closest approach. Never admits a hold alone."""
    for track in tracks:
        if isinstance(track, DiskTube):
            a, b = track.center((arrival, expiry))
            d = chord_distance(p-a, p-b)
            if np.any(d < contact+track.radius_m+track.uncertainty(arrival)):
                return False
        else:
            for face in (0, 1):
                speed = track.slope[face, 0]
                if abs(speed) > 1e-12:
                    t = np.clip((p[:, 0]-track.intercept[face, 0])/speed, arrival, expiry)
                    box = track.faces(t)
                    distance = norm(p-np.clip(p, box[:, 0], box[:, 1]))
                    if np.any(distance < contact+track.radius_m):
                        return False
    return True


def _contained_support(fresh: tuple[Tube, ...], prior: dict[str, Tube],
                       begin: float, end: float) -> bool:
    """Sufficient time-aligned containment for pointwise swept distance constraints."""
    if len(fresh) != len(prior):
        return False
    t = np.array([begin, end])
    for track in fresh:
        old = prior.get(track.track_id)
        if old is track:
            continue
        if old is None or old.radius_m < track.radius_m or type(old) is not type(track):
            return False
        if isinstance(old, RectangleTube):
            new_box, old_box = track.faces(t), old.faces(t)
            if np.any(new_box[:, 0] < old_box[:, 0]) or np.any(new_box[:, 1] > old_box[:, 1]):
                return False
        else:
            # The following difference is convex if the fresh curvature is
            # at least the old curvature, so its maximum is at an endpoint.
            if track.acceleration_mps2 < old.acceleration_mps2:
                return False
            excess = norm(track.center(t)-old.center(t))+track.uncertainty(t)-old.uncertainty(t)
            if np.any(excess > 0):
                return False
    return True


def _ordered_words(k: int, clauses: Sequence[tuple[int, int]]) -> Iterable[Signs]:
    """Try legal same-side words before distributed choices and switches."""
    seen: set[Signs] = set()
    if k:
        for sign in (1, -1):
            if all((a*sign < 0 or b*sign < 0) for a, b in clauses):
                word = (sign,)*k
                seen.add(word)
                yield word
    for word in side_words(k, clauses):
        if word not in seen:
            yield word
