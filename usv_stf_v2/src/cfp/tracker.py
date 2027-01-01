"""Shared v1 command boundary, independent veto and Layer 2 software receiver.

No route selection here. Navigation uses ENU ground velocity, body axes FLU.
Only the lagged plant outside this module sees private state or disturbances.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .adapter import command_type_for
from .geometry import (Array, ChannelFrame, array2, connected_length, contains,
                       dot, edge_distances, norm)
from .interface import (SCHEMA, FormationCommand, Header, HoldRequest, LinkStatus, Mission,
                        Navigation, Receipt, SafetyStopPolicy, Snapshot, WaypointSpeedCommand)
from .validation import (NS, Ingress, NavigationFix, integer, number,
                         validate_mission, validate_sample, vector)

ARM = 0.14
TICK_S = 0.02
SERVICE_FLOOR = 0.20
SOFTWARE_LIMIT = 1.15
StopReason = Literal["operator", "fault", "timeout", "complete", "planner"]


def project_velocity(wish: ArrayLike, reference: ArrayLike, cap: float = SOFTWARE_LIMIT) -> Array:
    """Forward half-plane and idle-or-service projection, both inputs [N,2].

    The caller includes the position feedback in wish.
    At a zero reference choose idle even with a nonzero position error.
    """
    u, wish = array2(reference), array2(wish).copy()
    if u.shape != wish.shape or not number(cap) or cap < 0:
        raise ValueError("incompatible velocity projection")
    if cap < SERVICE_FLOOR:
        return np.zeros_like(u)
    reference_speed = norm(u)
    axis = u / np.maximum(reference_speed, 1e-15)[:, None]
    wish -= np.minimum(0.0, dot(wish, axis))[:, None] * axis
    speed = norm(wish)
    positive = (speed > 0.10) & (reference_speed > 1e-12)
    length = np.where(positive, np.clip(speed, SERVICE_FLOOR, cap), 0.0)
    return wish * (length / np.maximum(speed, 1e-15))[:, None]


def velocity_proposal(reference: Array, estimate: Array, period_s: float,
                      cap: float = SOFTWARE_LIMIT) -> Array:
    """Use [3,N,2] jets at now, delivery, delivery+period and [N,2] current fix."""
    if reference.shape != (3, len(estimate), 2) or not 0 < period_s < np.inf:
        raise ValueError("proposal requires one delivery interval")
    mean = (reference[2] - reference[1])/period_s
    return project_velocity(mean + .82*(reference[0]-estimate), mean, cap)


@dataclass(frozen=True, slots=True)
class Waypoints:
    """Unclipped ray, clipped location [N,2], speed and advisory course [N]."""
    intended: Array
    target: Array
    speed: Array
    course: Array

    @property
    def targets(self) -> Array:
        return np.column_stack((self.target, self.speed))


def waypoints(position: ArrayLike, velocity: ArrayLike, yaw: ArrayLike, frame: ChannelFrame,
              cap: float = SOFTWARE_LIMIT) -> Waypoints:
    """Clip waypoint rays to the first connected inner-fence segment per member."""
    p, v, psi = array2(position), array2(velocity), np.asarray(yaw, dtype=float)
    if (p.shape != v.shape or psi.shape != (len(p),) or not np.isfinite(psi).all()
            or not number(cap) or cap < 0):
        raise ValueError("invalid waypoint batch")
    speed = norm(v)
    direction = v / np.maximum(speed, 1e-15)[:, None]
    speed = np.minimum(speed, cap)
    length = np.where(speed > 0.05, np.clip(0.55*speed, 0.75, 1.05), 0.55*speed)
    intended = p + length[:, None]*direction
    ratio = np.array([connected_length(a, b, frame.inner, frame.holes) for a, b in zip(p, intended)])
    length *= ratio
    move = (length > 0.10) & (speed > 0.02) & (cap >= SERVICE_FLOOR)
    target = p + direction * np.where(move, length, 0.0)[:, None]
    course = np.where(move, np.arctan2(direction[:, 1], direction[:, 0]), psi)
    return Waypoints(intended, target, np.where(move, speed, 0.0), course)


def speed_envelope(previous: Array, requested: Array, cap: float = SOFTWARE_LIMIT) -> Array:
    """[N,2] possible speed interval including old, pending, idle and service floor."""
    if (previous.shape != (len(requested), 2) or requested.ndim != 1
            or np.any(previous[:, 0] > previous[:, 1]) or not np.isfinite(previous).all()
            or not np.isfinite(requested).all() or np.any(requested < 0) or np.any(previous < 0)):
        raise ValueError("invalid service envelope")
    attainable = np.where(requested <= .02, 0., np.clip(requested, SERVICE_FLOOR, 3.0))
    if np.any(attainable > cap + 1e-12) or np.any(previous[:, 1] > cap + 1e-12):
        raise ValueError("speed service can exceed the cap")
    return np.column_stack((np.minimum(previous[:, 0], attainable),
                            np.maximum(previous[:, 1], attainable)))


class SpeedService:
    """Asynchronous service 178 surrogate, with one live worker per member.

    request() returns positive transaction IDs for newly started workers, zero
    otherwise. Delayed ACKs cannot update a newer generation or revive idle.
    """
    def __init__(self, trim: ArrayLike, cap: float = SOFTWARE_LIMIT):
        speed = np.asarray(trim, dtype=float)
        if (speed.ndim != 1 or not len(speed) or not np.isfinite(speed).all()
                or not 0 < cap <= 3 or np.any(speed < 0) or np.any(speed > cap)
                or np.any((speed > 0) & (speed < SERVICE_FLOOR))):
            raise ValueError("invalid trim")
        self.cap = cap
        self.accepted = speed.copy()
        self.pending = np.zeros_like(speed)
        self.busy = np.zeros(len(speed), dtype=np.int64)
        self.last_request_ns = np.full(len(speed), -400_000_000, dtype=np.int64)
        self._clock = -1
        self._serial = 0

    def request(self, requested: ArrayLike, at_ns: int) -> NDArray[np.int64]:
        """Update [N] attempted targets on delivery, leaving cached speed until ACK."""
        speed = np.asarray(requested, dtype=float)
        if (not integer(at_ns) or at_ns < self._clock or speed.shape != self.accepted.shape
                or not np.isfinite(speed).all() or np.any(speed < 0)):
            raise ValueError("invalid service request")
        idle = speed <= .02
        q = np.clip(speed, SERVICE_FLOOR, 3.)
        if np.any(~idle & (q > self.cap + 1e-12)):
            raise ValueError("service floor or request exceeds mission cap")
        start = (~idle & (self.busy == 0) & (at_ns - self.last_request_ns >= 400_000_000)
                 & (np.abs(q - self.accepted) >= 0.07 - 1e-12))
        self._clock = at_ns
        self._serial += 1
        self.accepted[idle] = self.pending[idle] = 0.
        self.busy[idle] = 0
        self.busy[start] = self._serial
        self.pending[start] = q[start]
        self.last_request_ns[start] = at_ns
        return np.where(start, self.busy, 0)

    def acknowledge(self, ids: NDArray[np.int64], success: ArrayLike,
                    at_ns: int) -> NDArray[np.bool_]:
        """Consume exactly matching live completions [N], including failures."""
        ok = np.asarray(success)
        if (not integer(at_ns) or at_ns < self._clock or ids.shape != self.busy.shape
                or ids.dtype.kind not in "iu" or ok.shape != self.busy.shape or ok.dtype.kind != "b"):
            raise ValueError("invalid speed acknowledgement")
        self._clock = at_ns
        match = (ids > 0) & (self.busy == ids)
        self.accepted[match & ok] = self.pending[match & ok]
        self.busy[match] = 0
        return match

    def deliver(self, requested: ArrayLike, at_ns: int) -> Array:
        """Offline profile with immediate successful ACK on each started worker."""
        ids = self.request(requested, at_ns)
        self.acknowledge(ids, ids > 0, at_ns)
        return self.accepted.copy()


def inverse_drive(force: Array) -> Array:
    """Desired screw newtons [...,2] to normalized port/starboard effort."""
    magnitude = np.abs(force)
    gain = np.minimum(1.0, magnitude / np.where(force >= 0, 26.0, 16.0))
    return np.where(magnitude < 1e-6, 0.0, np.sign(force)*(25 + 375*gain)/400)


def quantized_drive(applied: Array) -> tuple[NDArray[np.int64], Array]:
    """Ties-to-even counts and signed newtons [...,2], inclusive dead band."""
    if not np.isfinite(applied).all():
        raise ValueError("nonfinite screw command")
    counts = np.rint(400*np.clip(applied, -1, 1)).astype(np.int64)
    newtons = np.maximum(0, np.abs(counts)-25)/375 * np.where(counts >= 0, 26., -16.)
    return counts, newtons


@dataclass(frozen=True, slots=True)
class ControlStep:
    """Receiver audit. All pairs [N,2], common [N], two prior samples [2,N,2].

    requested, issued, lag_estimate and residual are surge N / yaw N m.
    Screw channels are port then starboard, never surge and sway.
    """
    requested: Array
    common: Array
    previous: Array
    raw: Array
    correction: Array
    applied: Array
    counts: NDArray[np.int64]
    screws: Array
    issued: Array
    lag_estimate: Array
    residual: Array


def allocate(requested: Array, previous_common: Array, history: Array,
             lag_estimate: Array) -> ControlStep:
    """Coupled 50 Hz mixer. Common state is saved before clipping the screws."""
    surge, moment = requested.T
    demands = np.column_stack((surge - moment/ARM, surge + moment/ARM)) * 0.5
    g = inverse_drive(demands)
    target = np.clip(g.mean(axis=1), -0.75, 0.75)
    common = previous_common + np.clip(target - previous_common, -0.012, 0.012)
    differential = (g[:, 1] - g[:, 0])/2
    raw = np.column_stack((common - differential, common + differential))
    correction = np.zeros_like(raw)
    applied = np.clip(raw + correction, -1.0, 1.0)
    counts, screws = quantized_drive(applied)
    issued = np.column_stack((screws.sum(axis=1), ARM*(screws[:, 1] - screws[:, 0])))
    estimate = issued + (lag_estimate - issued)*exp(-TICK_S/0.095)
    return ControlStep(requested, common, history.copy(), raw, correction, applied, counts,
                       screws, issued, estimate, requested-issued)


class FossenTracker:
    """Software waypoint receiver. The physical eight-state RK4 plant is external."""

    def __init__(self, n: int | None = None, trim_mps: ArrayLike = 0.0):
        if n is not None:
            self.reset(n, trim_mps)

    def reset(self, n: int | Mission, trim_mps: ArrayLike = 0.0) -> None:
        """Reset at declared straight trim or rest. History [2,N,2] oldest first."""
        if type(n) is not int:
            command_type_for(n)
            n = len(n.member_ids)
        if type(n) is not int or n < 1:
            raise ValueError("invalid fleet size")
        u = np.broadcast_to(np.asarray(trim_mps, dtype=float), (n,))
        if not np.isfinite(u).all() or np.any(u < 0) or np.any(u > SOFTWARE_LIMIT):
            raise ValueError("invalid trim")
        drag = (4.2 + 6.8*u)*u
        self.common = inverse_drive(drag/2)
        self.applied_history = np.broadcast_to(self.common[None, :, None], (2, n, 2)).copy()
        self.correction_history = np.zeros_like(self.applied_history)
        self.lag_estimate = np.column_stack((drag, np.zeros(n)))

    def control(self, nav: ArrayLike, target: ArrayLike, prior_applied: Array) -> Array:
        """Nav [N,6] = E,N,yaw,vE,vN,yaw_rate, target [N,3] = E,N,accepted.

        Return requested [N,2] loads for adapters that already own the mixer.
        The other owner retains the command history [2,N,2] in this mode.
        """
        state, waypoint = np.asarray(nav, dtype=float), np.asarray(target, dtype=float)
        n = len(self.common)
        if (prior_applied.shape != (2, n, 2) or not np.isfinite(prior_applied).all()
                or state.shape != (n, 6) or waypoint.shape != (n, 3) or not np.isfinite(state).all()
                or not np.isfinite(waypoint).all() or np.any(waypoint[:, 2] < 0)
                or np.any(waypoint[:, 2] > SOFTWARE_LIMIT + 1e-12)):
            raise ValueError("invalid receiver data")
        psi, ve, vn, r = state[:, 2:].T
        c, s = np.cos(psi), np.sin(psi)
        u, v = c*ve + s*vn, c*vn - s*ve
        delta = waypoint[:, :2] - state[:, :2]
        heading_error = np.arctan2(delta[:, 1], delta[:, 0]) - psi
        beta = np.arctan2(v, np.maximum(.22, u))
        idle = (waypoint[:, 2] <= .02) | (norm(delta) <= .10)
        ud = np.where(idle, 0., waypoint[:, 2]*np.maximum(.28, np.cos(heading_error)))
        rd = np.where(idle, 0., np.clip(3.3*np.sin(heading_error-.65*beta), -.70, .70))
        acc = np.clip(3.6*(ud-u), -.53, .46)
        surge = 7.2*acc - 12*v*r + (4.2 + 6.8*np.abs(u))*u
        moment = .88*4.8*(rd-r) + 4.8*u*v + (1.65 + 2.2*np.abs(r))*r
        return np.column_stack((surge, moment))

    def step(self, nav: ArrayLike, target: ArrayLike) -> ControlStep:
        """20 ms software tick with internal mixer, slew and prior-command histories."""
        requested = self.control(nav, target, self.applied_history)
        step = allocate(requested, self.common, self.applied_history,
                        self.lag_estimate)
        self.common = step.common.copy()
        self.lag_estimate = step.lag_estimate.copy()
        self.applied_history[0] = self.applied_history[1]
        self.applied_history[1] = step.applied
        self.correction_history[0] = self.correction_history[1]
        self.correction_history[1] = step.correction
        return step


SOFTWARE_POLICY = SafetyStopPolicy(
    500_000_000, 500_000_000, 2_500_000_000, 5*NS, 200_000_000, 400_000_000, 5,
    3*NS, .06, 2*NS, True,
)


@dataclass(slots=True)
class StopState:
    """Independent evidence per member. No field here asserts physical protection."""
    request_id: int | None = None
    requested_ns: int | None = None
    last_attempt_ns: int | None = None
    attempts: int = 0
    acknowledged: bool = False
    mode_confirmed: bool = False
    rest_observed: bool = False
    manual: bool = False
    unconfirmed: bool = True
    low_since_ns: int | None = None
    last_speed_ns: int | None = None


def navigation_reserve(fix: NavigationFix, frame: ChannelFrame, mission: Mission,
                       horizon: float, speed_bound: Array | None = None) -> float:
    """Independent short-lease veto, not a passage/stop certificate.

    Enclose the previous and attainable motion with one disk per member for
    the entire remaining lease. Include the measured closing speed of traffic.
    """
    p = fix.position
    radius = fix.radii
    vmax = norm(fix.velocity)
    if speed_bound is not None:
        vmax = np.maximum(vmax, speed_bound)
    travel = vmax*horizon
    if not contains(frame.outer, p, boundary=False).all() or not contains(frame.inner, p).all():
        return -np.inf
    reserve = float((edge_distances(frame.outer, p).min(1)-radius-travel).min())
    for hole in frame.holes:
        if contains(hole, p).any():
            return -np.inf
        reserve = min(reserve, float((edge_distances(hole, p).min(1)-radius-travel).min()))
    i, j = np.triu_indices(len(p), 1)
    required = np.maximum(mission.peer_distance_m, radius[i]+radius[j])
    reserve = min(reserve, float((norm(p[i]-p[j])-required-travel[i]-travel[j]).min()))
    for track in fix.tracks:
        position = track.position_m
        age = 0 if position.quality == "predicted" else position.age_upper_ns / NS
        reach = np.linalg.norm(track.ground_velocity_mps.data)*(horizon+age)
        d = norm(p - position.data) - radius - travel - track.radius_bound_m
        reserve = min(reserve, float(d.min()-mission.traffic_margin_m-reach))
    return reserve


class SafetySupervisor:
    """Independent supervisor. Explicit enable, latched veto, coordinated HOLD.

    An owner must call watchdog from its own clock even if the planner stalls.
    The planner never sees this object, links, ACKs or the session token.
    """
    def __init__(self, mission: Mission, session: str, policy: SafetyStopPolicy = SOFTWARE_POLICY,
                 *, speed_error_mps: float = 0.0, battery_min_v: float = 9.8,
                 command_high_water: int = 0):
        self.frame = validate_mission(mission)
        if (not isinstance(session, str) or not session or not integer(command_high_water)
                or not 0 <= speed_error_mps < np.inf or not 0 < battery_min_v < np.inf
                or not all(integer(v) and v > 0 for v in (
                    policy.max_nav_age_ns, policy.max_track_age_ns, policy.max_fc_age_ns,
                    policy.max_link_gap_ns, policy.max_decision_age_ns, policy.hold_retry_ns,
                    policy.hold_attempts, policy.hold_timeout_ns, policy.stop_dwell_ns))
                or not 0 < policy.stop_speed_mps < np.inf):
            raise ValueError("invalid supervisor profile")
        self.mission = mission
        self.session = session
        self.policy = policy
        self.speed_error_mps, self.battery_min_v = speed_error_mps, battery_min_v
        self.high_water = command_high_water
        self.ingress = Ingress()
        self.active = False
        self.latched = False
        self.reason: StopReason | None = None
        self.detail = "inhibited"
        self.stopped_ns: int | None = None
        self.last_ns = -1
        self.stops = {i: StopState() for i in mission.member_ids}
        self._hold_headers: dict[str, Header] = {}
        self._expiry_ns: int | None = None
        self._last_decision = -1

    def _header(self, member: str, index: int, now_ns: int, until_ns: int) -> Header:
        self.high_water += 1
        return Header(SCHEMA, self.session, member, self.high_water, index, now_ns, until_ns)

    def stop(self, reason: StopReason, now_ns: int, detail: str = "") -> None:
        """Only an explicit operator release can subsequently enable new decisions."""
        if not self.latched:
            self.reason, self.detail = reason, detail or reason
            self.stopped_ns = max(now_ns, self.last_ns, 0)
        self.active, self.latched = False, True
        self._expiry_ns = None

    def _link_ok(self, status: LinkStatus, now_ns: int, snapshot_ns: int) -> bool:
        return bool(status.connected is True and status.fc_connected is True
                    and integer(status.telemetry_rx_ns) and status.telemetry_rx_ns <= snapshot_ns
                    and now_ns - status.telemetry_rx_ns <= self.policy.max_link_gap_ns
                    and integer(status.fc_age_upper_ns)
                    and status.fc_age_upper_ns + now_ns-snapshot_ns <= self.policy.max_fc_age_ns)

    def _health(self, snapshot: Snapshot, now_ns: int) -> NavigationFix:
        obs = snapshot.observation
        if not integer(now_ns) or now_ns < self.last_ns or not integer(obs.at_ns) or now_ns < obs.at_ns:
            raise ValueError("clock regression")
        self.last_ns = now_ns
        by_id = {s.vessel_id: s for s in snapshot.links}
        if (len(by_id) != len(snapshot.links) or by_id.keys() != self.stops.keys()):
            raise ValueError("participant mismatch")
        for status in snapshot.links:
            if (not self._link_ok(status, now_ns, obs.at_ns) or status.rc_authority != "auto"
                    or status.actual_mode != "GUIDED" or status.armed_reported is not True
                    or not number(status.battery_v) or status.battery_v < self.battery_min_v
                    or (status.speed_ack_mps is not None and
                        (not number(status.speed_ack_mps)
                         or not 0 <= status.speed_ack_mps <= self.mission.max_ground_speed_mps))):
                raise ValueError("manual takeover, link, authority or power failure")
        lag = now_ns - obs.at_ns
        fix = self.ingress.accept(obs, self.mission.member_ids,
                                  nav_age_ns=self.policy.max_nav_age_ns-lag,
                                  track_age_ns=self.policy.max_track_age_ns-lag,
                                  require_coverage=self.policy.require_traffic_coverage)
        if (np.any(norm(fix.velocity) > self.mission.max_ground_speed_mps + 1e-12)
                or np.any(np.abs(fix.yaw_rate) >= pi/4)
                or navigation_reserve(fix, self.frame, self.mission, lag/NS) <= 0):
            raise ValueError("navigation or separation veto")
        return fix

    def enable(self, snapshot: Snapshot, now_ns: int, *, explicit_release: bool = False) -> bool:
        """Positive authorization by the owner after a fresh, complete safety check."""
        if self.active or (self.latched and not explicit_release):
            return False
        if self.latched and (snapshot.observation.at_ns <= self.stopped_ns
                             or snapshot.observation.decision_index <= self._last_decision):
            return False
        try:
            self._health(snapshot, now_ns)
        except (ValueError, TypeError, AttributeError, OverflowError):
            self.stop("fault", now_ns, "preflight failed")
            return False
        self.active, self.latched = True, False
        self.reason, self.detail, self.stopped_ns = None, "", None
        self._hold_headers.clear()
        self.stops = {i: StopState() for i in self.mission.member_ids}
        self._expiry_ns = min(self.mission.deadline_ns, now_ns + self.mission.decision_period_ns)
        return True

    def watchdog(self, snapshot: Snapshot, now_ns: int, *, emergency: bool = False,
                 terminal: bool = False) -> bool:
        """Call independently of decide(). No successful ping can extend a lease."""
        if terminal or emergency:
            self.stop("complete" if terminal else "operator", now_ns)
        if not self.active:
            return False
        if self._expiry_ns is None or now_ns >= min(self._expiry_ns, self.mission.deadline_ns):
            self.stop("timeout", now_ns, "decision lease expired")
            return False
        try:
            self._health(snapshot, now_ns)
        except (ValueError, TypeError, AttributeError, OverflowError) as exc:
            self.stop("fault", now_ns, str(exc))
        return self.active

    def holds(self, snapshot: Snapshot, now_ns: int) -> tuple[HoldRequest, ...]:
        """Retry one immutable request per authorized writer. Preserve manual control."""
        if not self.latched or not integer(now_ns) or now_ns < self.last_ns:
            return ()
        self.last_ns = now_ns
        obs = snapshot.observation
        if not integer(obs.at_ns) or obs.at_ns > now_ns or obs.schema != SCHEMA:
            return ()
        links = {s.vessel_id: s for s in snapshot.links}
        states = {s.vessel_id: s for s in obs.members}
        if len(links) != len(snapshot.links) or len(states) != len(obs.members):
            return ()
        result = []
        policy = self.policy
        deadline = self.stopped_ns + policy.hold_timeout_ns
        for key, record in self.stops.items():
            link = links.get(key)
            record.manual = link is not None and link.rc_authority == "manual"
            fresh = link is not None and self._link_ok(link, now_ns, obs.at_ns)
            authorized = fresh and link.rc_authority == "auto"
            if (authorized and record.request_id is not None and now_ns < deadline
                    and link.telemetry_rx_ns > record.requested_ns
                    and integer(link.hold_ack_id) and link.hold_ack_id == record.request_id):
                record.acknowledged = True
            new_mode = bool(authorized and record.acknowledged
                            and obs.at_ns - link.fc_age_upper_ns > record.requested_ns
                            and (link.actual_mode == "HOLD" or link.armed_reported is False))
            record.mode_confirmed = new_mode and (record.mode_confirmed or now_ns < deadline)
            record.unconfirmed = not record.mode_confirmed
            # Rest is separate and starts at a real post-stop speed acquisition.
            try:
                speed = states[key].ground_velocity_mps
                validate_sample(speed, 2, obs.at_ns, policy.max_nav_age_ns-(now_ns-obs.at_ns))
                if (speed.quality == "predicted" or speed.capture_ns < self.stopped_ns
                        or norm(np.asarray(speed.data)) + self.speed_error_mps >= policy.stop_speed_mps):
                    raise ValueError("no rest observation")
                if (record.last_speed_ns is None or speed.capture_ns < record.last_speed_ns
                        or speed.capture_ns - record.last_speed_ns > policy.max_nav_age_ns):
                    record.low_since_ns = speed.capture_ns
                record.last_speed_ns = speed.capture_ns
                record.rest_observed = speed.capture_ns - record.low_since_ns >= policy.stop_dwell_ns
            except (KeyError, TypeError, ValueError, AttributeError):
                record.low_since_ns = record.last_speed_ns = None
                record.rest_observed = False
            if (not authorized or now_ns >= deadline or record.mode_confirmed
                    or record.attempts >= policy.hold_attempts
                    or (record.last_attempt_ns is not None
                        and now_ns - record.last_attempt_ns < policy.hold_retry_ns)):
                continue
            if record.request_id is None:
                header = self._header(key, max(self._last_decision, 0), now_ns, deadline)
                self._hold_headers[key] = header
                record.request_id = header.command_id
                record.requested_ns = now_ns
            record.last_attempt_ns = now_ns
            record.attempts += 1
            result.append(HoldRequest(self._hold_headers[key], self.reason))
        return tuple(result)


class Dispatcher:
    """Single v1 waypoint writer. Frozen decisions have one or two opportunities."""

    def __init__(self, supervisor: SafetySupervisor):
        self.supervisor = supervisor
        self._batch: FormationCommand | None = None
        self._attempts: set[int] = set()
        self._outstanding: dict[str, Header] = {}
        self.last_waypoints: Waypoints | None = None
        self.effective_speeds: Array | None = None

    def begin(self, index: int, cutoff_ns: int) -> None:
        """Reserve the original lease before computing. No extension for late solves."""
        s = self.supervisor
        period = s.mission.decision_period_ns
        if (not s.active or not integer(index) or not integer(cutoff_ns)
                or index*period != cutoff_ns or index <= s._last_decision
                or cutoff_ns < s.last_ns or cutoff_ns >= s.mission.deadline_ns
                or (s._last_decision >= 0 and (index != s._last_decision+1 or self._batch is None))
                or self._outstanding):
            s.stop("timeout", s.last_ns, "invalid cutoff, missing decision or unconfirmed transport")
            return
        s._last_decision, s.last_ns = index, cutoff_ns
        s._expiry_ns = min(cutoff_ns + min(period, s.policy.max_decision_age_ns),
                           s.mission.deadline_ns)
        self._batch = None
        self._attempts.clear()

    def dispatch(self, command: FormationCommand, snapshot: Snapshot, now_ns: int,
                 *, deadline_missed: bool = False) -> tuple[Navigation, ...]:
        """Validate the entire proposal before producing any fresh wire IDs."""
        s, m = self.supervisor, self.supervisor.mission
        if not s.active:
            return s.holds(snapshot, now_ns)
        if deadline_missed or not integer(now_ns) or now_ns >= s._expiry_ns:
            s.stop("timeout", now_ns if integer(now_ns) else s.last_ns, "missed decision")
        elif getattr(command, "request_stop", None) is True:
            s.stop("planner", now_ns)
        if s.latched:
            return s.holds(snapshot, now_ns)
        try:
            index = command.decision_index
            cutoff = s._last_decision*m.decision_period_ns
            if (not integer(index) or index != s._last_decision or not cutoff <= now_ns < s._expiry_ns
                    or type(command.request_stop) is not bool or command.member_ids != m.member_ids
                    or not isinstance(command.velocity_en_mps, tuple)
                    or len(command.velocity_en_mps) != len(m.member_ids)
                    or not all(vector(v, 2) for v in command.velocity_en_mps)
                    or (self._batch is not None and command != self._batch)
                    or snapshot.observation.decision_index != index
                    or snapshot.observation.at_ns < cutoff or self._outstanding):
                raise ValueError("partial, changed or unconfirmed batch")
            fix = s._health(snapshot, now_ns)
            opportunity = (now_ns - cutoff) // 100_000_000
            if opportunity in self._attempts:
                return ()
            cap = min(m.max_ground_speed_mps, SOFTWARE_LIMIT)
            wp = waypoints(fix.position, command.velocity_en_mps, fix.yaw, s.frame, cap)
            links = {link.vessel_id: link for link in snapshot.links}
            prior = []
            for key in m.member_ids:
                ack = links[key].speed_ack_mps
                prior.append((0., cap) if ack is None else (ack, ack))
            previous = np.array(prior)
            if self.effective_speeds is not None:
                previous[:, 1] = np.maximum(previous[:, 1], self.effective_speeds[:, 1])
            envelope = speed_envelope(previous, wp.speed, cap)
            h = (s._expiry_ns - snapshot.observation.at_ns)/NS
            if navigation_reserve(fix, s.frame, m, h, envelope[:, 1]) <= 0:
                raise ValueError("old or attainable speed fails lease check")
            self._batch = command
            self._attempts.add(opportunity)
            self.last_waypoints, self.effective_speeds = wp, envelope
            batch = []
            for i, key in enumerate(m.member_ids):
                header = s._header(key, index, now_ns, s._expiry_ns)
                self._outstanding[key] = header
                batch.append(WaypointSpeedCommand(header, tuple(map(float, wp.target[i])),
                                                  float(wp.speed[i]), float(wp.course[i])))
            return tuple(batch)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            s.stop("fault", now_ns, str(exc))
            return s.holds(snapshot, now_ns)

    def receipts(self, receipts: Sequence[Receipt], now_ns: int) -> bool:
        """Final transport outcomes for the batch. A local send never confirms HOLD."""
        s = self.supervisor
        seen = {r.vessel_id: r for r in receipts}
        good = bool(s.active and self._outstanding and len(seen) == len(receipts)
                    and seen.keys() == self._outstanding.keys() and integer(now_ns)
                    and now_ns >= s.last_ns)
        if good:
            for key, h in self._outstanding.items():
                r = seen[key]
                if (r.command_id != h.command_id or not integer(r.command_id)
                        or not integer(r.at_ns) or not h.issued_ns <= r.at_ns <= now_ns
                        or r.at_ns >= h.valid_until_ns or r.status != "sent"):
                    good = False
                    break
        self._outstanding.clear()
        if not good:
            s.stop("fault", now_ns, "incomplete or failed transport")
        else:
            s.last_ns = now_ns
        return good
