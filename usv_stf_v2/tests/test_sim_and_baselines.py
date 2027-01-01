"""Public-interface, physics, equation, native and validation regressions.

From the containing workspace use
  .venv/bin/python -m pytest -v usv_stf_v2/tests/test_sim_and_baselines.py
The suite uses development and synthetic fixtures plus the locked validation
evidence. No held-out scenario is constructed.
"""
from __future__ import annotations

import ast
from dataclasses import fields, replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from usv_stf_v2.baselines import BASELINES, make_baseline
from usv_stf_v2.baselines.affine_ifds import (
    affine_column, guidance, ifds, interference_weights, printed_stress, slack_qp,
    speed_qp, yaw_qp,
)
from usv_stf_v2.baselines.apf_ltv_mpc import (
    attraction, bank_field, bspline_weights, condensed, lift_incremental,
    local_qps, observer_step,
)
from usv_stf_v2.baselines.common import Array, Fix, Survey, norm, order_column, staged
from usv_stf_v2.baselines.improved_apf import escape_points, peer_force, sigmoid
from usv_stf_v2.baselines.prediction import GuidanceModel, chord_squared, polar
from usv_stf_v2.baselines.presets import PRESETS
from usv_stf_v2.baselines.rigid_opt import minimum_width, rotate
from usv_stf_v2.baselines.serial_sipp import forbidden_departure, propagate, safe_intervals
from usv_stf_v2.experiments import paired, tune_baselines
from usv_stf_v2.sim.fossen_plant import (
    ARM, CONTROL_DT, LAG, RADIUS, Environment, FossenPlant, Hydro, TwinScrew,
    demands, drive, imagine, inverse_drive, mix, quantize, rhs, rk4_step, trim_state,
)
from usv_stf_v2.sim.geometry import ConnectedFence, segment_distance, swept_distance
from usv_stf_v2.sim.harness import Execution, replay_plant, run_episode
from usv_stf_v2.sim.metrics import Recovery, WaitEvidence, paired_endpoints
from usv_stf_v2.sim.qualification import spawn_reaction
from usv_stf_v2.sim.scenarios import (
    Driver, SCENARIOS, Scenario, layout_offsets, make_scenario, strip_benchmark,
)
from usv_stf_v2.sim.sensors import Sensors, initial_observation
from usv_stf_v2.sim.tracker_layer2 import SpeedService, Supervisor, dispatch
from usv_stf_v2.sim.types import (
    CONTROL_NS, DECISION_NS, FormationCommand, Mission, SCHEMA, SensorObservation,
)
from usv_stf_v2.sim.wire import decode, encode, validate_command, validate_observation

ROOT = Path(__file__).resolve().parents[1]
STRICT = Execution(raise_policy_errors=True)
METHODS = tuple(PRESETS)
LAYOUTS = ((3, "triangle"), (5, "v"), (5, "trapezoid"), (5, "staggered"))


def dev(scenario: str, n: int, index: int = 0) -> Scenario:
    """Development assignment only. No manifest or split reaches a planner."""
    offset = (int(scenario[1:])-1)*12+(6 if n == 5 else 0)+index
    return make_scenario(scenario, 3_000_001+offset, n, variant_index=index)


def test_fossen_trim_and_signed_power_identity() -> None:
    x = trim_state(np.array([[1., 0.], [2., 2.]]), .63, yaw=.73)
    derivative = rhs(x, x[:, 6:8])
    assert_allclose(derivative[:, :2], np.tile(.63*np.array([math.cos(.73), math.sin(.73)]), (2, 1)))
    assert_allclose(derivative[:, 2:], 0., atol=1e-14)
    rng = np.random.default_rng(12)
    state = rng.normal(size=(64, 8))
    h = Hydro(1.12, .89, .82)
    xdot = rhs(state, np.zeros((64, 2)), hydro=h)
    nu = state[:, 3:6]
    masses = np.array(h.masses[1:])
    damping = h.damping*(np.array([4.2, 14., 1.65])+abs(nu)*np.array([6.8, 24., 2.2]))
    power = np.sum(masses*nu*xdot[:, 3:6], axis=1)
    supplied = np.sum(nu[:, [0, 2]]*state[:, 6:], axis=1)
    # Coriolis is power-orthogonal. No direct sway input exists.
    assert_allclose(power, supplied-np.sum(damping*nu**2, axis=1), atol=2e-12)
    assert np.all(power <= supplied)
    assert_allclose(xdot[:, 6:], -state[:, 6:]/(LAG*h.lag))
    perturbed = rhs(state, np.ones((64, 2)), hydro=h)
    assert_allclose(perturbed[:, :6], xdot[:, :6])
    with pytest.raises(ValueError):
        rhs(state, np.zeros((64, 3)))


def test_command_sign_deadband_tie_saturation_and_arm() -> None:
    pair = np.array([[3., 1.], [-2.3, 4.9], [26., -16.]])
    assert_allclose(demands(mix(pair)), pair)
    assert mix(pair)[0, 1] == -2*ARM
    q = np.array([-401., -26., -25., -24.5, 0., 24.5, 25., 25.5, 26.5, 401.])/400.
    assert_allclose(quantize(q), [-400., -26., -25., -24., 0., 24., 25., 26., 26., 400.])
    assert_allclose(drive(q), [-16., -16./375, 0., 0., 0., 0., 0., 26./375, 26./375, 26.])
    assert_allclose(inverse_drive(np.array([-100., 0., 100.])), [-1., 0., 1.])


def test_allocator_history_jerk_and_reset() -> None:
    allocator = TwinScrew(2, .7)
    old = allocator.applied_history.copy()
    raw = old.copy()
    for i in range(12):
        prior = allocator.common.copy()
        cmd = np.array([[70., 1.], [-24., -6.]])*(-1.)**i
        out = allocator.allocate(cmd, np.full((2, 2), .2))
        assert np.max(abs(out.common-prior)) <= .01200000001
        assert_allclose(out.prior_applied, old)
        assert_allclose(out.applied, np.clip(out.raw+out.correction, -1., 1.))
        assert_allclose(out.raw_jerk, (out.raw-2.*raw[1]+raw[0])/CONTROL_DT**2)
        assert_allclose(out.applied_jerk, (out.applied-2.*old[1]+old[0])/CONTROL_DT**2)
        assert_allclose(out.issued, mix(drive(out.applied)))
        raw = np.stack([raw[1], out.raw])
        old = np.stack([old[1], out.applied])
    allocator.reset()
    assert np.all(allocator.applied_history == 0.)
    assert np.all(allocator.correction_history == 0.)
    with pytest.raises(ValueError):
        allocator.reset(history=old)


@pytest.mark.parametrize("rate", [200, 400])
@pytest.mark.parametrize("n", [3, 5])
def test_compiled_rk4_matches_independent_vector_equations(rate: int, n: int) -> None:
    rng = np.random.default_rng(436+n)
    initial = rng.uniform(-.21, .21, (n, 8))
    initial[:, 0] = 2.*np.arange(n)
    initial[:, 3] += .53
    h = Hydro(.91, 1.14, .78)
    wind = Environment(-.08, .81, .11, .74, True)
    plant = FossenPlant(initial, rate_hz=rate, duration_s=.32, hydro=h, env=wind)
    x = initial.copy()
    for k in range(16):
        held = rng.uniform([-2., -.55], [6., .50], (n, 2))
        assert plant.advance_issued(held) == rate//50
        for j in range(rate//50):
            x = rk4_step(x, held, 1/rate, hydro=h, env=wind, t=k/50+j/rate)
        assert_allclose(plant.state, x, rtol=0., atol=3e-13)
    assert (plant.rows[:, 12] > 0.).all()
    with pytest.raises(RuntimeError):
        plant.advance_issued(held)


def test_torch_imagination_keeps_early_gradient() -> None:
    import torch
    initial = torch.tensor(trim_state(np.array([[0., 0.], [3., 0.]]), .6),
                           dtype=torch.float64, requires_grad=True)
    commands = torch.tensor(np.tile([3., .2], (5, 2, 1)), dtype=torch.float64, requires_grad=True)
    path = imagine(initial, commands)
    assert path.shape == (6, 2, 8)
    cost = path[-1, :, :3].sum()
    d0, du = torch.autograd.grad(cost, (initial, commands), create_graph=True)
    assert torch.isfinite(d0).all() and torch.isfinite(du).all()
    assert torch.all(du[0].abs() > 1e-9)
    eps = 2e-5
    cmd = np.tile([3., .2], (5, 2, 1))
    z = np.zeros_like(cmd)
    z[0, 0, 1] = eps
    x = trim_state(np.array([[0., 0.], [3., 0.]]), .6)
    fd = (imagine(x, cmd+z)[-1, :, :3].sum()-imagine(x, cmd-z)[-1, :, :3].sum())/(2*eps)
    assert du[0, 0, 1].item() == pytest.approx(fd, abs=2e-10)


@pytest.mark.parametrize("scenario", ["S1", "S9", "S10", "S11"])
@pytest.mark.parametrize("n", [3, 5])
def test_held_50hz_tape_and_rate_refinement(scenario: str, n: int) -> None:
    case = dev(scenario, n, 1)
    out = run_episode(case, make_baseline(METHODS[1], 0), max_seconds=2., profile=STRICT)
    tape = out.trace
    assert tape is not None and len(tape.duration_s) == 100 and len(tape.commands) == 10
    assert len(tape.states) == 401
    assert not np.any(tape.correction)
    assert_allclose(tape.prior_applied[2:, 0], tape.applied[:-2])
    assert_allclose(tape.prior_applied[1:, 1], tape.applied[:-1])
    assert_allclose(tape.issued, mix(drive(tape.applied)))
    replay = replay_plant(case, tape, 200)
    assert np.array_equal(replay.states, tape.states)
    assert np.array_equal(replay.rows, tape.sweeps)
    refined = replay_plant(case, tape, 400)
    assert_allclose(refined.states[::2, :, :6], tape.states[:, :, :6], rtol=0., atol=2e-7)
    assert_allclose(refined.states[::2, :, 6:], tape.states[:, :, 6:], rtol=0., atol=1e-6)
    assert_allclose(refined.rows[:, 12].sum(), out.energy_j, rtol=2e-8)
    assert_allclose(out.applied_jerk_rms, np.sqrt(np.mean(tape.applied_jerk**2)))
    assert_allclose(out.raw_jerk_rms, np.sqrt(np.mean(tape.raw_jerk**2)))
    assert [(e.sent_tick, e.due_tick) for e in tape.dispatches[:4]] == [
        (2, 5), (5, 8), (12, 15), (15, 18)]
    assert tape.delivered_ids == tuple(range(1, 21))


@pytest.mark.parametrize("kind", ["traffic", "peer"])
def test_simultaneous_swept_tunneling_and_first_hit(kind: str) -> None:
    assert swept_distance((-1., 0.), (1., 0.), (0., -1.), (0., 1.)) == 0.
    # Intersecting spatial segments visited at different fractions need not collide.
    assert segment_distance((-1., 0.), (1., 0.), (0., -3.), (0., 1.)) == 0.
    assert swept_distance((-1., 0.), (1., 0.), (0., -3.), (0., 1.)) > .4
    if kind == "traffic":
        initial = trim_state(np.zeros((1, 2)), 0.)
        traffic = np.array([[[-2., 0.]], [[2., 0.]], [[3., 0.]], [[4., 0.]], [[5., 0.]]])
        plant = FossenPlant(initial, duration_s=.02, traffic_xy=traffic, traffic_radii=np.array([.2]))
    else:
        # Tiny diagnostic disks exchange order between two consecutive samples.
        initial = trim_state(np.array([[-.0015, 0.], [.0015, 0.]]), .6)
        initial[1, 2] = np.pi
        plant = FossenPlant(initial, duration_s=.02, radii=np.array([.0002, .0002]))
    assert plant.contact is None
    assert plant.advance_issued(initial[:, 6:]) == 1
    assert plant.contact and plant.contact.kind == kind
    assert plant.contact.time_s == .005 and plant.contact.gap_m < 0.
    with pytest.raises(RuntimeError):
        plant.step(np.zeros((len(initial), 2)))


def test_touch_static_crossing_and_connected_fence() -> None:
    base = dev("S1", 3)
    box = ((10., -.5), (10.001, -.5), (10.001, .5), (10., .5))
    channel = replace(base.mission.channel, static_exclusions_en_m=(box,))
    p = trim_state(np.array([[9.999, 0.]]), .75)
    plant = FossenPlant(p, duration_s=.02, radii=np.array([.0001]), chart=channel)
    plant.advance_issued(p[:, 6:])
    assert plant.contact and plant.contact.kind == "static" and plant.contact.time_s == .005
    fence = ConnectedFence(channel)
    assert_allclose(fence.clip((9.8, 0.), (10.6, 0.)), [10., 0.])
    assert_allclose(dispatch(np.array([[9.8, 0.]]), np.array([[.7, 0.]]), 1., fence),
                    [[10., 0., .7]])
    initial = trim_state(np.array([[RADIUS, 0.]]), 0.)
    touched = FossenPlant(initial, duration_s=.02, chart=channel)
    assert touched.contact and touched.contact.kind == "bank" and touched.contact.time_s == 0.


def test_partial_terminal_interval_and_paired_prefix() -> None:
    case = dev("S1", 3)
    x, y = case.initial_xy[0]
    # Deliberately inadmissible diagnostic crossing forces the third RK4 tick.
    obstacle = Driver((x, y-2.1), (0., 100.))
    crash = replace(case, drivers=(obstacle,), qualification=None)
    run = run_episode(crash, make_baseline(METHODS[1], 0), max_seconds=.4, profile=STRICT)
    assert run.contact and run.elapsed_s == .015 and run.trace is not None
    assert run.trace.duration_s.tolist() == [.015]
    assert len(run.trace.states) == 4 and run.steps[0].physical_ticks == 3
    assert run.steps[0].control_ticks == 1 and run.steps[0].end_s == .015
    assert not run.endpoint(.015).survived and run.endpoint(.014).survived
    assert replay_plant(crash, run.trace).contact == run.contact
    other = run_episode(case, make_baseline(METHODS[1], 0), max_seconds=.4)
    a, b = paired_endpoints(run, other)
    assert not a.survived and b.survived and a.time_s == b.time_s == .015
    with pytest.raises(ValueError):
        run.endpoint(.016)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("n", [3, 5])
def test_scenario_admission_sensing_and_dispatch(scenario: str, n: int) -> None:
    index = 1 if scenario in ("S12", "S10", "S9") else 0
    case = dev(scenario, n, index)
    assert case.qualification is not None
    assert case.qualification.reaction_s >= 2.
    assert spawn_reaction(case) == case.qualification.reaction_s
    assert case.qualification.bypass_gap_m > .005
    assert case.qualification.rejected_layouts < 8
    assert case.initial_state.shape == (n, 8)
    assert np.ptp(case.initial_state[:, 1]) > 0.
    m = case.mission
    assert m.decision_period_ns == DECISION_NS
    assert decode(encode(m)) == m
    obs = initial_observation(case)
    assert decode(encode(obs)) == obs
    assert obs.schema == SCHEMA and obs.at_ns == 0
    validate_observation(obs, m)
    assert len(obs.members) == n and len(obs.traffic) == len(case.drivers)
    trial = run_episode(case, make_baseline(METHODS[1], 0), max_seconds=.6, profile=STRICT)
    assert trial.status == "truncated" and trial.survived and trial.progress > 0.
    assert trial.trace is not None and trial.trace.observations[0] == obs
    assert trial.trace.exception is None
    if scenario == "S7":
        assert case.minimum_exposure_s == case.duration_s == 240.
    elif scenario == "S10":
        assert trial.trace.observations[1].members[0].position_m.age_upper_ns >= 100_000_000
    elif scenario == "S11":
        assert len(set(case.hydro)) == n
    elif scenario == "S12":
        assert case.timed_strip and m.max_ground_speed_mps == 1.


def test_speed_service_hold_and_supervision() -> None:
    initial = np.array([[4., 0., .7]])
    request = initial.copy()
    worker = SpeedService(initial, 1., ack_delay_ticks=2)
    request[:, 2] = .74
    assert worker.tick(0, request)[0, 2] == .7
    request[:, 2] = .82
    assert worker.tick(1, request)[0, 2] == .7
    assert worker.tick(3)[0, 2] == .82
    request[:, 2] = .95
    assert worker.tick(4, request)[0, 2] == .82
    worker.tick(21, request)
    assert worker.tick(22, hold=True)[0, 2] == 0.
    assert worker.tick(23)[0, 2] == 0.
    case = dev("S4", 3)
    obs = initial_observation(case)
    supervisor = Supervisor(case.mission)
    assert supervisor.begin(obs)
    planner = make_baseline(METHODS[0], 0)
    planner.reset(case.mission)
    proposal = planner.decide(obs)
    assert supervisor.admit(proposal, DECISION_NS-1)
    assert not supervisor.admit(proposal, DECISION_NS)
    assert supervisor.reason == "expired"
    assert not supervisor.admit(proposal, 0)
    failure = run_episode(case, planner, max_seconds=.4,
                          profile=Execution(failed_dispatch_id=1, raise_policy_errors=True))
    assert failure.stop_reason == "delivery_rejected" and failure.stop_time_s == .10
    assert failure.trace and not failure.trace.delivered_ids and not failure.protected_wait


def test_lost_coverage_has_no_positive_wait_credit() -> None:
    case = dev("S4", 3)
    degraded = replace(case, sensor=replace(case.sensor, coverage_loss_s=.20))
    trial = run_episode(degraded, make_baseline(METHODS[5], 0), max_seconds=1.)
    assert not trial.success and not trial.protected_wait and trial.stop_time_s == .20
    assert trial.trace and trial.trace.hold_ack_ns == 200_000_000
    assert not np.any(trial.trace.target[10:, :, 2])
    plant = case.plant(200, .2)
    for _ in range(10):
        plant.advance_issued(plant.state[:, 6:].copy())
    xy = np.array(case.initial_xy)
    evidence = WaitEvidence(0., .1, xy-.3, xy+.3, True, True)
    assert evidence.coverage(plant, .2) == (False, .1)
    assert replace(evidence, expiry_s=.2).coverage(plant, .2) == (True, 0.)
    assert not replace(evidence, expiry_s=math.inf).coverage(plant, .2)[0]


def test_wire_boundary_and_no_privileged_planner_imports() -> None:
    assert {f.name for f in fields(SensorObservation)} == {
        "schema", "decision_index", "at_ns", "members", "traffic", "traffic_coverage"}
    assert {f.name for f in fields(Mission)} == {
        "channel", "member_ids", "offsets_m", "start_finish_s_m", "nominal_duration_ns",
        "deadline_ns", "max_ground_speed_mps", "peer_distance_m", "traffic_margin_m",
        "decision_period_ns"}
    assert tuple(BASELINES) == METHODS and len(METHODS) == 6
    for path in (ROOT/"baselines").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "experiments" not in module and "cfp" not in module
                if module.startswith("sim"):
                    assert module in ("sim.types", "sim.wire")
                    assert all(name.name in ("FormationCommand", "Mission", "SensorObservation",
                                             "TrafficTrack", "VesselState", "validate_mission",
                                             "validate_observation") for name in node.names)
            if isinstance(node, ast.Import):
                assert all(name.name in ("math", "numpy") for name in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"getattr", "open", "eval", "exec", "__import__"} or (
                    node.func.id == "getattr" and path.name == "common.py")
    obs = initial_observation(dev("S4", 3))
    with pytest.raises(ValueError):
        encode(dev("S4", 3))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decode(encode(obs)+b"x")
    body = json.loads(encode(obs)[4:])
    assert isinstance(body["payload"]["at_ns"], str)
    body["payload"]["future_driver"] = True
    payload = json.dumps(body).encode()
    with pytest.raises(ValueError):
        decode(len(payload).to_bytes(4, "big")+payload)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [3, 5])
def test_private_future_changes_cannot_change_prefix(method: str, n: int,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    original = dev("S7", n)
    delay = replace(original.sensor, period_ticks=5, delay_ticks=10)
    base = replace(original, sensor=delay, qualification=None)
    new_driver = replace(base.drivers[0], brake_s=.4)
    changed = replace(base, drivers=(new_driver, *base.drivers[1:]))
    x = run_episode(base, make_baseline(method, 0), max_seconds=1.2, profile=STRICT)
    y = run_episode(changed, make_baseline(method, 0), max_seconds=1.2, profile=STRICT)
    tx, ty = x.trace, y.trace
    assert tx and ty and len(tx.commands) == len(ty.commands) == 6
    assert not np.array_equal(tx.traffic_xy[120], ty.traffic_xy[120])
    assert tx.observations[:4] == ty.observations[:4]
    assert tx.input_hashes[:4] == ty.input_hashes[:4]
    assert tx.observations[4] != ty.observations[4]
    assert tx.commands[:4] == ty.commands[:4]
    assert np.array_equal(tx.states[:161], ty.states[:161])
    assert np.array_equal(tx.applied[:40], ty.applied[:40])
    # Fresh object, round-tripped frames only, with scenario access disabled.
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("planner attempted to read traffic truth")
    monkeypatch.setattr(Scenario, "traffic", forbidden)
    policy = make_baseline(method, 0)
    for _ in range(2):
        policy.reset(decode(encode(base.mission)))
        for obs, expected in zip(tx.observations, tx.commands):
            command = policy.decide(decode(encode(obs)))
            validate_command(command, base.mission, obs.decision_index)
            assert command == expected == decode(encode(command))
            sizes = norm(np.array(command.velocity_en_mps))
            assert np.all((sizes == 0.) | (sizes >= .20-1e-10))
            assert max(sizes) <= base.mission.max_ground_speed_mps+1e-10


@pytest.mark.parametrize("method", METHODS)
def test_future_duplicate_stale_and_lost_contact_fail_closed(method: str) -> None:
    case = dev("S10", 5, 5)
    stream = Sensors(case, 31)
    xy, v = case.traffic(np.arange(31)/50.)
    frames = []
    for k in range(31):
        stream.acquire(k, case.initial_state, xy[k], v[k])
        if k % 10 == 0:
            frames.append(stream.snapshot(k))
    assert frames[1].members[0].position_m.capture_ns == 0
    assert frames[2].members[0].position_m.capture_ns == 10*CONTROL_NS
    assert frames[2].members[0].position_m.rx_ns == 20*CONTROL_NS
    a = frames[0]
    position = a.members[0].position_m
    planner = make_baseline(method, 0)
    for bad in (replace(position, capture_ns=1), replace(position, rx_ns=1),
                replace(position, age_upper_ns=500_000_001), replace(position, quality="stale"),
                replace(position, covariance=(1., 2., 1.)), replace(position, data=(math.nan, 1.))):
        planner.reset(case.mission)
        obs = replace(a, members=(replace(a.members[0], position_m=bad), *a.members[1:]))
        assert planner.decide(obs).request_stop
        assert planner.decide(a).request_stop
    for bad in (a, replace(frames[1], traffic=()), replace(frames[1], traffic_coverage="degraded")):
        planner.reset(case.mission)
        assert not planner.decide(a).request_stop
        assert planner.decide(bad).request_stop
    planner.reset(case.mission)
    for frame in frames[:3]:
        assert not planner.decide(frame).request_stop
    last = frames[-1]
    old = replace(last.traffic[0].ground_velocity_mps, source_seq=0)
    assert planner.decide(replace(last, traffic=(
        replace(last.traffic[0], ground_velocity_mps=old),))).request_stop


@pytest.mark.parametrize("n,layout", LAYOUTS)
def test_rigid_and_affine_reference_families(n: int, layout: str) -> None:
    slots = layout_offsets(n, layout)
    angle = np.deg2rad(np.array([-177., -40., 0., 40., 98.]))
    transformed = rotate(slots, angle)
    distances = norm(transformed[:, :, None]-transformed[:, None])
    assert_allclose(distances, np.broadcast_to(distances[0], distances.shape), atol=1e-12)
    assert minimum_width(slots) <= np.min(np.ptp(transformed[:, :, 1], axis=1))+1e-12
    sample = np.linspace(0., 1., 1001)
    a, b = np.triu_indices(n, 1)
    line = slots @ affine_column(slots, 1.4)
    assert np.linalg.matrix_rank(line) == 1
    for target in (line, order_column(slots, 1.4), order_column(slots, 1.4, reverse_ties=True)):
        path = staged(slots, target, sample)
        assert_allclose(path[0], slots, atol=1e-13)
        assert_allclose(path[-1], target, atol=1e-13)
        assert np.min(norm(path[:, a]-path[:, b])) >= 1.05
    affine = staged(slots, line, sample)
    assert_allclose(slots @ (np.linalg.pinv(slots) @ affine), affine, atol=2e-12)


def test_taper_has_finite_edge_and_strip_clock() -> None:
    case = dev("S12", 5, 1)
    chart = Survey(case.mission)
    a, b = chart.gate
    stations = np.array([a, a+.01, (a+b)/2, b-.01, b])
    lo, hi = chart.bounds(stations, RADIUS)
    assert_allclose(hi, .3, atol=1e-12)
    assert_allclose(lo, -.3, atol=1e-12)
    triangle, five = strip_benchmark(3), strip_benchmark(5)
    assert triangle["affine_s"] == pytest.approx(triangle["free_s"])
    assert five["affine_s"] == pytest.approx(7.8157568057)
    assert five["free_possible"] and not five["affine_possible"]
    assert not strip_benchmark(5, 7.1)["free_possible"]


def test_field_circles_sigmoid_and_pair_conservation() -> None:
    p = np.array([[2., 4.], [3., -2.]])
    radii = np.array([1.2, 1.4])
    for sign in (-1., 1.):
        q = escape_points(p, radii, sign)
        assert_allclose(norm(q-p), radii+.66)
        assert_allclose((q-p)[:, 1], sign*radii)
        assert np.all(q[:, 0] < p[:, 0])
    assert_allclose(sigmoid(np.array([-1000., 0., 1000.])), [0., .5, 1.], atol=1e-18)
    case = dev("S4", 3)
    fix = Survey(case.mission).align(initial_observation(case))
    assert_allclose(peer_force(fix, 1.7, .9).sum(0), 0., atol=1e-14)


def test_m37_stress_guidance_and_weight_corner_cases() -> None:
    weights = printed_stress()
    p = np.array([[350., 500.], [375., 465.], [380., 515.]])
    assert weights.shape == (4, 3)
    assert_allclose(weights@(p+1.) - weights@p, 1., atol=1.5e-5)
    assert_allclose(interference_weights(np.array([.4])), [1.])
    assert_allclose(interference_weights(np.array([1., 1.])), [.5, .5])
    assert_allclose(interference_weights(np.array([1., .2])), [1., 0.])
    assert_allclose(interference_weights(np.full(3, .5)), [.25]*3)
    eps = 1e-5
    x = np.array([-5.-eps, -5., -5.+eps])
    phi = guidance(x, np.ones(3)*2.)
    assert phi[1] == pytest.approx(math.atan(-.4))
    assert np.ptp(np.diff(phi)/eps) < 1e-6


def test_m37_interference_approach_departure_and_dynamic_sign() -> None:
    p = np.array([-1., 0.])
    c = np.zeros((1, 2))
    axes = np.ones((1, 2))
    u = np.array([1., 0.])
    assert_allclose(ifds(p, u, c, c, axes), [0., -1.])
    assert_allclose(ifds(p, -u, c, c, axes), -u)
    assert_allclose(ifds(p, u, c, c, axes, iota=0.), [0., 0.])
    assert_allclose(ifds(p, u, c[:0], c[:0], axes[:0]), u)
    assert_allclose(ifds(p*4., u, c, c, axes), u)
    moving = np.array([[2., 0.]])
    assert_allclose(ifds(p, u, c, moving, axes, relative_test=True), u)
    assert_allclose(ifds(p, u, c, moving, axes), [2., 1.])
    with pytest.raises(ValueError):
        ifds(np.zeros(2), u, c, c, axes)


def test_m37_qp_literal_vs_reference_derivative_and_hard_boundary() -> None:
    p = np.zeros((1, 2))
    args = (0, p, p, 0., 1., 0., 0., 2.)
    literal, _ = speed_qp(*args)
    consistent, _ = speed_qp(*args, consistent=True)
    assert literal == pytest.approx(.5)
    assert consistent == pytest.approx(1.6)
    assert yaw_qp(.4, 0.) < 0. and yaw_qp(-.4, 0.) > 0.
    assert yaw_qp(0., .5) == 0.
    assert yaw_qp(.7, -9.) == -1.04
    hard, _ = slack_qp(3., (.5, 6.), [(1., -1.5, 0., .1)])
    assert hard == pytest.approx(1.5)
    with pytest.raises(ValueError):
        slack_qp(3., (.5, 6.), [(1., 1., 0., .1)])
    # Check both signs of h independently by exhaustive scalar minimization.
    rows = [(1.2, -.5, .8, .1), (-.4, .8, -.7, .11)]
    opt, slack = slack_qp(.7, (0., 1.), rows)
    grid = np.linspace(0., 1., 100001)
    cost = (grid-.7)**2
    for k, (a, b, h, l) in enumerate(rows):
        assert a*opt+b <= h*slack[k]+1e-9
        cost += (np.maximum(0., a*grid+b+l*h)/h)**2
    assert abs(grid[cost.argmin()]-opt) < 1e-5


def test_m13_field_jump_observer_and_spline() -> None:
    displacement = np.array([[0., 1.], [0., -2.]])
    assert_allclose(attraction(displacement, 2., 1., capped=False), [[0., -2.], [0., 0.]])
    assert_allclose(attraction(displacement, 2., 1., capped=True), [[0., -2.], [0., 2.]])
    potential, magnitude = bank_field(np.array([.5, .999999, 1., 2.]), 2., 1., 1., 2.)
    assert potential[1] < 1e-10 and potential[2] == .125 and potential[3] == 0.
    assert np.all(magnitude[:-1] > 0.) and magnitude[-1] == 0.
    estimate, disturbance = observer_step(*[np.array([v]) for v in (1., 0., .2, .1)], .1, 2., 3.)
    assert_allclose(estimate, [.85])
    assert_allclose(disturbance, [-.24])
    b, db = bspline_weights(np.arange(1, 11)*.2, .60)
    assert_allclose(b.sum(axis=1), 1.)
    assert_allclose(db.sum(axis=1), 0., atol=1e-14)
    assert_allclose(db @ (.6*np.arange(-1, b.shape[1]-1)), 1.)


def test_m13_incremental_prediction_and_corrected_condensation() -> None:
    # Illustrative three-output marine model, published sampling and horizons.
    a = np.array([[.91, .02, 0.], [-.01, .86, .035], [0., -.015, .80]])
    b = .1*np.array([[1./7.2, 0.], [0., 0.], [0., 1./.88]])
    phi, gamma, psi = lift_incremental(a, b, 20, 5)
    assert phi.shape == (60, 5) and gamma.shape == (60, 10) and psi.shape == (60, 3)
    with pytest.raises(ValueError):
        _ = phi.T @ phi + np.eye(10)  # printed post-Eq. 30 formula
    initial = np.array([.69, .06, .05, 1.1, .02])
    disturbance = np.array([.007, .001, -.004])
    du = np.linspace(-.03, .04, 10)
    x, u = initial[:3].copy(), initial[3:].copy()
    direct = []
    for k in range(20):
        if k < 5:
            u += du[2*k:2*k+2]
        x = a@x+b@u+disturbance
        direct.extend(x)
    base = phi@initial+psi@disturbance
    assert_allclose(base+gamma@du, direct, atol=1e-12)
    reference = np.tile([.72, 0., 0.], 20)
    q, r = np.tile([1., 1., .5], 20), np.tile([.7, .5], 5)
    h, g = condensed(gamma, base-reference, q, r)
    def objective(z: Array) -> float:
        return float(np.sum(q*(base+gamma@z-reference)**2)+np.sum(r*z*z))
    eps = 1e-5
    fd = [(objective(du+e)-objective(du-e))/(2*eps) for e in np.eye(10)*eps]
    assert_allclose(h@du+g, fd, atol=1e-9)
    assert np.linalg.eigvalsh(h).min() > 0.


@pytest.mark.parametrize("n", [3, 5])
def test_time_varying_prediction_jacobian(n: int) -> None:
    case = dev("S1", n)
    f = Survey(case.mission).align(initial_observation(case))
    model = GuidanceModel(.2*np.arange(1, 11))
    u = np.tile(polar(f.v)[:, None, :], (1, 10, 1))
    u[:, :, 0] += np.linspace(0., .17, 10)
    u[:, :, 1] += np.linspace(.02, .48, 10)
    nominal = model.rollout(f, u)
    gv, gp = model.sensitivity(nominal, 5)
    for j in range(10):
        z = np.zeros_like(u)
        z[:, j//2:, j % 2] = 1e-6
        plus, minus = model.rollout(f, u+z), model.rollout(f, u-z)
        assert_allclose((plus.velocity-minus.velocity)/2e-6, gv[..., j], atol=3e-9)
        assert_allclose((plus.position-minus.position)/2e-6, gp[..., j], atol=3e-9)
    assert np.ptp(gv[0, :, 0, 1]) > .05


def test_local_qp_hard_increment_and_finite_peer_slack() -> None:
    h = np.tile(np.eye(2), (2, 1, 1))
    g = np.array([[-2., 1.], [1., -2.]])
    a = np.tile(np.vstack((np.eye(2), -np.eye(2))), (2, 1, 1))
    b = np.full((2, 4), .5)
    soft = np.zeros_like(b)
    soft[1, 1] = .5
    z, slack = local_qps(h, g, a, b, soft)
    assert_allclose(z, [[.5, -.5], [-.5, 1.]])
    assert_allclose(slack[1, 1], .5)
    assert np.max((a@z[..., None])[..., 0]-b-slack) < 1e-9


def test_sipp_capsule_projection_and_wait_window() -> None:
    rng = np.random.default_rng(321)
    a, b, v = rng.normal(0., 2., (3, 1200, 2))
    v[::29] = 0.
    r = rng.uniform(.1, 2.1, len(a))
    lo, hi = forbidden_departure(a, b, v, r)
    for t in np.arange(-5., 5., .01):
        hit = chord_squared(a-t*v, b-t*v) <= r*r
        assert np.array_equal((lo <= t) & (hi >= t), hit)
    safe = safe_intervals([(-2., .1), (.9, 2.), (.8, 1.), (2.5, 2.5)], 3.)
    assert len(safe) == 3
    assert safe[0][0] > .1 and safe[0][1] < .8 and safe[1][0] > 2.
    assert safe[1][1] < 2.5 < safe[2][0]
    # Nominal crossing at t=1. Delay by sqrt(2)*R to reach exact tangency.
    paths = np.array([[[[-1., 0.]], [[1., 0.]]]])
    obs = np.array([[0., -1., 0., 1., .1]])
    windows = propagate(paths, np.array([0., 2.]), obs, np.array([[.25]]), 2.)
    assert len(windows[0]) == 1 and windows[0][0][1] == 2.
    assert windows[0][0][0] == pytest.approx(math.sqrt(2.)*.25)


def test_paired_counts_and_two_holm_families() -> None:
    discordance = paired.mcnemar([1, 1, 1, 0], [0, 0, 1, 1])
    assert discordance == {"n": 4, "a_only": 2, "b_only": 1, "difference": .25, "p": 1.}
    for event in ("margin", "impact"):
        comparisons = {f"{event}-{m}-{n}": .002 for m in METHODS for n in (3, 5)}
        adjusted = paired.holm(comparisons)
        assert len(adjusted) == 12 and set(adjusted.values()) == {.024}
    assert paired.signed_rank([.1, .2], [.1, .2]) == 1.
    assert paired.paired_bootstrap([1., 2.], [0., 1.], ["a", "b"], repeats=50) == (1., 1.)
    with pytest.raises(ValueError):
        paired.compare([], [], expected=[("S1", 3, 3_000_001, "triangle")])

