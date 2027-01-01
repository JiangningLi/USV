"""Sole offline clock owner for the matched planner and complete-system tiers."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns
from typing import Literal

import numpy as np

from .fossen_plant import Array, FossenPlant, drive, mix
from .geometry import ConnectedFence
from .metrics import BUDGET_MS, Recovery, WaitEvidence, score
from .scenarios import Scenario
from .sensors import Packet, Sensors
from .tracker_layer2 import Layer2Tracker, SpeedService, Supervisor, Tracker, dispatch
from .types import (CONTROL_NS, DECISION_NS, EpisodeResult, FormationCommand,
                    FormationPlanner, SensorObservation)
from .wire import encode, validate_mission


@dataclass(frozen=True, slots=True)
class DispatchEvent:
    decision_index: int
    command_id: int
    sent_tick: int
    due_tick: int
    expires_ns: int
    target: Array  # [N,3] requested waypoint east, north, speed
    cost_ms: float


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    """Arrays in physical time P, receiver time T, decision time D and dispatch time W.

    Actual control intervals can end early. Control pairs are [T,N,2] in port,
    starboard order, generalized pairs are surge N and yaw N m. Reading lagged
    state from control endpoints uses cumulative duration, never rounded-up time.
    """
    states: Array  # [P+1,N,8]
    traffic_xy: Array  # [P+1,M,2]
    sweeps: Array  # [P,13] four gaps, eight IDs, energy
    local_nav: Array  # [T,N,6]
    target: Array  # [T,N,3] delivered waypoint and effective speed
    requested: Array
    raw: Array
    correction: Array
    applied: Array
    counts: Array
    screw_n: Array
    issued: Array
    prior_applied: Array  # [T,2,N,2] oldest, newest
    common: Array  # [T,N]
    raw_jerk: Array
    applied_jerk: Array
    delivered: Array  # [T,N,2] final lagged surge and moment
    duration_s: Array  # [T]
    acquisitions: tuple[Packet, ...]
    observations: tuple[SensorObservation, ...]
    input_hashes: tuple[str, ...]
    commands: tuple[FormationCommand, ...]
    dispatches: tuple[DispatchEvent, ...]
    delivered_ids: tuple[int, ...]
    setup_ms: float
    latency_ms: tuple[float, ...]
    transaction_ms: tuple[float, ...]
    stop_reason: str | None
    stop_time_s: float | None
    hold_ack_ns: int | None
    hold_mode_ns: int | None
    hold_rest_ns: int | None
    exception: str | None


@dataclass(frozen=True, slots=True)
class Execution:
    """Fixed-latency offline profile or deadline-enforced host timing.

    Fault times are supervisor-only. They never travel with a decision.
    """
    timing: Literal["offline", "deadline"] = "offline"
    speed_ack_delay_ticks: int | None = 0
    authority_lost_tick: int | None = None
    failed_dispatch_id: int | None = None
    hold_confirmed: bool = True
    raise_policy_errors: bool = False

    def __post_init__(self) -> None:
        if self.timing not in ("offline", "deadline"):
            raise ValueError("invalid timing profile")


def _control_buffers(t: int, n: int) -> dict[str, Array]:
    """Preallocate full tick records. Slicing trims all data after first contact."""
    buffers = {k: np.empty((t, n, 2)) for k in ("requested", "raw", "correction", "applied", "counts",
               "screw_n", "issued", "raw_jerk", "applied_jerk", "delivered")}
    buffers.update(local_nav=np.empty((t, n, 6)), target=np.empty((t, n, 3)),
                   prior_applied=np.empty((t, 2, n, 2)), common=np.empty((t, n)),
                   duration_s=np.empty(t))
    return buffers


def run_episode(case: Scenario, planner: FormationPlanner, *, rate_hz: int = 200,
                max_seconds: float | None = None, record: bool = True,
                tracker: Tracker | None = None, profile: Execution = Execution(),
                wait_evidence: WaitEvidence | None = None) -> EpisodeResult:
    """Run on the public reset/decide API only. No scenario handles cross that API.

    max_seconds is an explicit debug censor, with no change to the public
    deadline. A replacement tracker still uses the same sensors, speed service,
    command history, clipped allocator and lagged RK4 plant.
    """
    mission = case.mission
    validate_mission(mission)
    if mission.decision_period_ns != DECISION_NS:
        raise ValueError("benchmark requires 200 ms decision leases")
    until = case.duration_s if max_seconds is None else min(case.duration_s, max_seconds)
    plant = case.plant(rate_hz, until)
    controls = (len(plant.rows) + rate_hz//50 - 1) // (rate_hz//50)
    sensor = Sensors(case, controls)
    _, velocity = case.traffic(np.arange(controls) / 50.)
    recovery = Recovery(case)
    supervisor = Supervisor(mission)
    fence = ConnectedFence(mission.channel)
    receiver = Layer2Tracker() if tracker is None else tracker
    log = _control_buffers(controls, case.n)
    history: list[SensorObservation] = []
    digests: list[str] = []
    commands: list[FormationCommand] = []
    sends: list[DispatchEvent] = []
    received: list[int] = []
    inflight: dict[int, DispatchEvent] = {}
    latency: list[float] = []
    transaction: list[float] = []
    issue: str | None = None
    started = perf_counter_ns()
    try:
        planner.reset(mission)
        receiver.reset(mission)
    except Exception as exc:
        if profile.raise_policy_errors:
            raise
        issue = f"{type(exc).__name__}: {exc}"
        supervisor.stop(0, "reset_failure")
        receiver = Layer2Tracker()
        receiver.reset(mission)
    setup = (perf_counter_ns() - started) / 1e6
    if record:
        mission_bytes = encode(mission)
        prior_digest = sha256(mission_bytes)
    service: SpeedService | None = None
    proposal: FormationCommand | None = None
    ready_tick = 0
    used = 0
    for k in range(controls):
        if plant.contact:
            break
        at_ns = k * CONTROL_NS
        phase = k % 10
        if phase == 0 and plant.time_s >= case.minimum_exposure_s and recovery.ready(plant):
            break
        nav = sensor.acquire(k, plant.state, plant.traffic[plant.index], velocity[k])
        if service is None:
            requested = np.broadcast_to(np.array([case.trim_speed, 0.]), (case.n, 2))
            initial = dispatch(nav[:, :2], requested, mission.max_ground_speed_mps, fence)
            service = SpeedService(initial, mission.max_ground_speed_mps, profile.speed_ack_delay_ticks)
        healthy = profile.authority_lost_tick is None or k < profile.authority_lost_tick
        if not healthy:
            supervisor.stop(at_ns, "authority")
        if phase == 0 and supervisor.reason is None:
            start = perf_counter_ns()
            obs = sensor.snapshot(k)
            proposal = None
            if supervisor.begin(obs, healthy=healthy):
                before = perf_counter_ns()
                try:
                    proposal = planner.decide(obs)
                except Exception as exc:
                    if profile.raise_policy_errors:
                        raise
                    issue = f"{type(exc).__name__}: {exc}"
                    supervisor.stop(at_ns, "policy_exception")
                elapsed = (perf_counter_ns() - before) / 1e6
                latency.append(elapsed)
                if supervisor.reason is None:
                    if not supervisor.admit(proposal, at_ns):
                        proposal = None
                cost = (perf_counter_ns() - start) / 1e6
                transaction.append(cost)
                ready_tick = k + 2
                if profile.timing == "deadline":
                    if cost > BUDGET_MS:
                        supervisor.stop(at_ns + int(BUDGET_MS * 1e6), "deadline")
                        proposal = None
                    elif cost > 40.:
                        ready_tick = k + 5
                if record:
                    history.append(obs)
                    prior_digest.update(encode(obs))
                    digests.append(prior_digest.hexdigest())
                    if proposal is not None and isinstance(proposal, FormationCommand):
                        commands.append(proposal)
        # Two sends of the frozen proposal at +40 and +100 ms, respectively.
        # They receive new IDs, never a fresh decision lease.
        if (phase in (2, 5) and proposal is not None and supervisor.reason is None
                and k >= ready_tick):
            started_send = perf_counter_ns()
            if supervisor.admit(proposal, at_ns, healthy=healthy):
                goal = dispatch(nav[:, :2], np.asarray(proposal.velocity_en_mps, dtype=float),
                                mission.max_ground_speed_mps, fence)
                event = DispatchEvent(k//10, len(sends) + 1, k, k+3, supervisor.expiry_ns, goal,
                                      (perf_counter_ns()-started_send)/1e6)
                sends.append(event)
                inflight[k+3] = event
        delivery = None
        if supervisor.reason is None and k in inflight:
            event = inflight.pop(k)
            if at_ns >= event.expires_ns or event.command_id == profile.failed_dispatch_id:
                supervisor.stop(at_ns, "delivery_rejected")
            else:
                delivery = event.target
                received.append(event.command_id)
        if supervisor.reason is not None:
            inflight.clear()
            supervisor.record_hold(k, nav, acknowledged=profile.hold_confirmed,
                                   mode_confirmed=profile.hold_confirmed)
        target = service.tick(k, delivery, hold=supervisor.reason is not None)
        if tracker is None:
            act = receiver.control(nav, target, plant.allocator.applied_history)
        else:
            # A native tracker may mutate its own arrays but cannot modify
            # service state or the actual allocator history.
            act = receiver.control(nav.copy(), target.copy(), plant.allocator.applied_history.copy())
        prior_index = plant.index
        allocation = plant.step(act)
        log["local_nav"][k] = nav
        log["target"][k] = target
        for key in ("requested", "raw", "correction", "applied", "counts", "screw_n", "issued",
                    "prior_applied", "common", "raw_jerk", "applied_jerk"):
            log[key][k] = getattr(allocation, key)
        log["delivered"][k] = plant.state[:, 6:8]
        log["duration_s"][k] = (plant.index - prior_index) / rate_hz
        used = k + 1
    p = plant.index
    tape = EpisodeTrace(
        states=plant.states[:p+1], traffic_xy=plant.traffic[:p+1], sweeps=plant.rows[:p],
        **{key: value[:used] for key, value in log.items()},
        acquisitions=tuple(sensor.raw), observations=tuple(history), input_hashes=tuple(digests),
        commands=tuple(commands), dispatches=tuple(sends), delivered_ids=tuple(received),
        setup_ms=setup, latency_ms=tuple(latency), transaction_ms=tuple(transaction),
        stop_reason=supervisor.reason,
        stop_time_s=None if supervisor.stopped_ns is None else supervisor.stopped_ns / 1e9,
        hold_ack_ns=supervisor.hold_ack_ns, hold_mode_ns=supervisor.mode_confirmed_ns,
        hold_rest_ns=supervisor.rest_ns, exception=issue)
    return score(case, plant, tape, recovery, keep_trace=record, wait=wait_evidence,
                 truncated=until < case.duration_s)


def replay_plant(case: Scenario, trace: EpisodeTrace, rate_hz: int = 200) -> FossenPlant:
    """Hard replay of the applied 50 Hz tape, never the original requested loads."""
    duration = round(float(trace.duration_s.sum()) * rate_hz) / rate_hz
    if duration <= 0:
        raise ValueError("no control interval to replay")
    plant = case.plant(rate_hz, duration)
    for cmd, hold in zip(mix(drive(trace.applied)), trace.duration_s):
        ticks = round(float(hold) * rate_hz)
        if abs(ticks / rate_hz - float(hold)) > 1e-10:
            raise ValueError("unaligned partial control interval")
        plant.advance_issued(cmd, ticks)
        if plant.contact:
            break
    return plant

