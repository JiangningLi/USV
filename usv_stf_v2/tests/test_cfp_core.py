"""Offline CFP reference, causality, wire, execution and timing regressions.

Run with python -m pytest -v -s tests/test_cfp_core.py from usv_stf_v2.
No simulator handles, scripted futures or scoring state enter the planner.
"""
from __future__ import annotations

from dataclasses import fields, replace
from fractions import Fraction
from itertools import permutations, product
from math import hypot, pi, sqrt
from pathlib import Path
from random import Random
from time import perf_counter_ns
from typing import Sequence

import numpy as np
import pytest

from usv_stf_v2.sim.harness import Execution, run_episode
from usv_stf_v2.sim.scenarios import Driver, SensorProfile, make_scenario
from usv_stf_v2.sim.wire import decode, encode, validate_command
from usv_stf_v2.src.cfp import (SCHEMA, CFPConfig, CFPPlanner, ChannelMap, Dispatcher,
                                FormationCommand, FossenTracker, Limits, Mission, Portal,
                                SafetySupervisor, Sample, SensorObservation, SpeedService,
                                TimedGate, TrafficTrack, VesselState)
from usv_stf_v2.src.cfp.causal_tree import (
    Atom, Bound, ObservationTree, encounter_caps, family_cut, last_receipt_ns,
    latest_report_deadline, latest_split, metric, orientation_cut, overlap_components,
    select, side_conflicts, side_words, solve_sides, tarjan,
)
from usv_stf_v2.src.cfp.geometry import (
    Array, ChannelFrame, DiskTube, FleetGeometry, RectangleTube, SignedOrder, centroid_band,
    chord_distance, connected_length, eroded_bank, monotone_banks, norm, polygon, rotation,
    shape_map, strip_window,
)
from usv_stf_v2.src.cfp.interface import LinkStatus, Receipt, Snapshot, WaypointSpeedCommand
from usv_stf_v2.src.cfp.tracker import (allocate, project_velocity, quantized_drive,
                                        speed_envelope, velocity_proposal, waypoints)
from usv_stf_v2.src.cfp.witness import (
    Domain, MotionBuilder, Trajectory, gate_occupancy, passage_times, refuge_sites,
    terminal_dwell, trapezoid, verify,
)

NS = 1_000_000_000
Track = tuple[float, float, float, float]
T8_SPEED = .6564877525593653
T8_STATION = 68.37254389290351
T8_SPACING = 15.636043122301562
T8_OFFSET = -1.1392183044753023


def rows(p: Array) -> tuple[tuple[float, float], ...]:
    return tuple((float(x), float(y)) for x, y in p)


def v_template(n: int) -> Array:
    j = np.arange(n)-(n-1)/2
    p = np.column_stack((-1.30*abs(j), .94*j))
    return p-p.mean(0)


def triangle() -> Array:
    angle = np.arange(3)*2*pi/3
    return 1.25*np.column_stack((np.cos(angle), np.sin(angle)))


def stagger(n: int) -> Array:
    j = np.arange(n)
    p = np.column_stack((1.5*(j-j.mean()), .08*(-1.)**j))
    return p-p.mean(0)


def fold() -> Array:
    half = sqrt(1.25**2*3/4-.456**2)
    length = half+hypot(1.875, half)
    return np.array([[2*length/3, 0], [half-length/3, .456], [-half-length/3, -.456]])


def mission(p: Array, start: float = 4., finish: float = 36., speed: float = .7,
            duration: float = 80., half: float = 5., length: float = 42.,
            top: tuple[tuple[float, float], ...] | None = None,
            peer: float = 1.05, yaw: float = 0.) -> Mission:
    bank = np.array(top if top else ((0., half), (length, half)))
    ring = np.vstack((bank, bank[::-1]*[1., -1.]))
    origin = np.array([0., 0.]) if yaw == 0 else np.array([8., 12.])
    outer = rows(ring @ rotation(yaw).T + origin)
    line = rows(np.array([[0., 0.], [length, 0.]]) @ rotation(yaw).T + origin)
    frame = ChannelMap((30., 120.), tuple(map(float, origin)), yaw, line, outer, outer, ())
    return Mission(frame, tuple(f"v{i}" for i in range(len(p))), rows(p), (start, finish),
                   round((finish-start)/speed*NS), round(duration*NS), 1.15, peer, .48, NS//5)


def observation(m: Mission, t: float = 0., speed: float | None = None,
                traffic: Sequence[Track] = (), xy: Array | None = None,
                *, age_s: float = 0., nav: Array | None = None) -> SensorObservation:
    at = round(t*NS)
    cap = at-round(age_s*NS)
    if speed is None:
        speed = (m.start_finish_s_m[1]-m.start_finish_s_m[0])/(m.nominal_duration_ns/NS)
    yaw = m.channel.channel_yaw_rad
    if xy is None:
        offset = np.asarray(m.offsets_m)
        local = offset-offset.mean(0)+[m.start_finish_s_m[0]+speed*(t-age_s), 0.]
        xy = local @ rotation(yaw).T + m.channel.channel_zero_en_m
    if nav is None:
        u = rotation(yaw) @ [speed, 0.]
        nav = np.column_stack((xy, np.broadcast_to((yaw, *u, 0.), (len(xy), 4))))

    def sample(*data: float) -> Sample:
        return Sample(tuple(map(float, data)), "measured", cap//20_000_000, cap, cap,
                      at-cap, (0., 0., 0.) if len(data) == 2 else (0.,))

    members = tuple(VesselState(label, .381, sample(*a[:2]), sample(*a[3:5]), sample(a[2]),
                                sample(a[5]), 3, 10, 1.) for label, a in zip(m.member_ids, nav))
    tracks = tuple(TrafficTrack(f"t{i}", sample(x, y), sample(u, v), .381, "cooperative", cap)
                   for i, (x, y, u, v) in enumerate(traffic))
    return SensorObservation(SCHEMA, at//m.decision_period_ns, at, members, tracks, "available")


def throat() -> tuple[Mission, SensorObservation, CFPConfig]:
    top = ((0., 4.7), (35.55, 4.7), (37.45, 3.75), (38.55, 3.75), (40.45, 4.7), (76., 4.7))
    m = mission(triangle(), finish=72., speed=.575, duration=133.3, length=76., top=top)
    obs = observation(m, speed=.575, traffic=((72+1.25*sqrt(3), 0., -.575, 0.),))
    cfg = CFPConfig(epsilon_p_m=.055, epsilon_v_mps=0., enable_deformation=False,
                    enable_speed_coord=False, angles_deg=(30., 40.))
    return m, obs, cfg


def gate_case(n: int, received: float | None = 4.8) -> tuple[Mission, SensorObservation, CFPConfig]:
    m = mission(stagger(n), 7.4, 24.9, .70, 30., 3., 32.)
    cfg = CFPConfig(gate=TimedGate((12., 20.), (12., 13.), 1., 21., received,
                                    guaranteed=received is not None))
    return m, observation(m, speed=.70), cfg


def t8(mirror: int = 1) -> tuple[Mission, SensorObservation, CFPConfig]:
    m = mission(fold(), finish=86., speed=.575, duration=150., half=4., length=90.)
    tracks = [(T8_STATION+j*T8_SPACING, mirror*T8_OFFSET*(-1)**j, -T8_SPEED, 0.) for j in (0, 1)]
    obs = observation(m, speed=.575, traffic=tracks)
    cfg = CFPConfig(epsilon_p_m=.055, epsilon_v_mps=0., enable_deformation=False,
                    enable_rotation=False, enable_speed_coord=False)
    return m, obs, cfg


def run_one(m: Mission, obs: SensorObservation, cfg: CFPConfig) -> tuple[CFPPlanner, FormationCommand]:
    p = CFPPlanner(cfg)
    p.reset(m)
    return p, p.decide(obs)


def test_free_angle_cut_is_local_and_full_cruise_is_built() -> None:
    m, obs, cfg = throat()
    p = triangle() @ rotation(pi/6).T
    top = np.asarray(m.channel.outer_en_m[:6])
    west = np.array([72+1.25*sqrt(3)-.575*61, 0.])

    def cut(radius: float, error: float):
        return orientation_cut(p, 39.075, 61, top, np.full(3, .561), west,
                               np.full(3, 1.477), angle_radius_rad=radius*pi/180,
                               scale_radius=error, residual_radius_m=error, station_radius_m=error,
                               track_slot=2, bank_slot=1, sign=1, ids=m.member_ids,
                               track_id="t0", cell="angle interval")

    assert cut(0., 0.).deficit_m > .16292
    assert cut(3.1396484375, .005).deficit_m > .0000737
    assert cut(10., .005) is None
    planner, command = run_one(m, obs, cfg)
    a = planner.last_audit
    assert not command.request_stop and a.mode == "PASS_AND_RECOVER"
    assert a.worst_bank_m > 0 and a.worst_traffic_m > 0 and a.worst_peer_m > 0
    assert "rotation 40" in a.selected_cell and a.cuts
    path = a.reference[0]
    t = np.arange(0, 112., .05)
    np.testing.assert_allclose(path.at(t, 1).mean(axis=1)[:, 0], .575, atol=1e-10, rtol=0.)
    fit = planner.fleet.fit(path.at(61.))
    np.testing.assert_allclose(fit.F, rotation(np.deg2rad(40)), atol=1.e-12)
    np.testing.assert_allclose(path.at(133.3), planner.fleet.P0+[72., 0.], atol=1.e-10)
    assert terminal_dwell(path, a.arrival_s, planner.fleet.P0, np.array([72., 0.]), 2.)
    assert a.expiry_s == pytest.approx(133.3)


@pytest.mark.parametrize("n", [3, 5, 7, 9])
def test_strip_bound_and_attainment(n: int) -> None:
    k = (n-1)//2
    fleet = FleetGeometry(v_template(n))
    results = [strip_window(k, .6, 2*k, 1., 1., 2*k+3.4, affine=a) for a in (False, True)]
    assert results[0].duration_s == pytest.approx(2*k+1.6*k)
    assert results[1].duration_s == pytest.approx(2*k+2*sqrt(k*k-.36))
    for result in results:
        assert fleet.distances(result.positions).min() == pytest.approx(1.0)
        assert abs(result.positions[:, 1]).max() <= .30
        fit = fleet.fit(result.positions)
        np.testing.assert_allclose(fleet.B.T @ fit.Z, 0, atol=1e-12)
        np.testing.assert_allclose(fleet.compose(fit.center, fit.F, fit.Y), result.positions, atol=1e-12)
        if result.affine or k == 1:
            assert norm(fit.Z).max() < 1e-12
        else:
            assert norm(fit.Z).max() > .03287
    if k == 1:
        assert results[0].duration_s == results[1].duration_s
    else:
        assert results[0].duration_s < results[1].duration_s


def test_five_hull_74_opening_and_strict_stagger() -> None:
    m = mission(v_template(5), peer=1.)
    answers = []
    for residual in (False, True):
        planner = CFPPlanner(CFPConfig(enable_nonaffine_residual=residual))
        planner.reset(m)
        answers.append(planner.strip_window(.6, 4., 1., 1., 7.4))
    assert answers[0].duration_s == pytest.approx(7.8157568057)
    assert answers[0].entry_s is None
    assert answers[1].duration_s == pytest.approx(7.2)
    assert answers[1].entry_s == pytest.approx((0., .2))
    for affine in (False, True):
        assert strip_window(2, .6, 4., 1., 1., 7.1, affine=affine).entry_s is None
        assert strip_window(2, .6, 4., 1., 1., 8., affine=affine).entry_s is not None
    assert strip_window(2, .6, 4., 1., 1., 7.2, affine=False).entry_s == (0., 0.)
    with pytest.raises(ValueError):
        strip_window(2, .6, 3., 1., 1., 7.4, affine=True)
    j = np.arange(5)
    strict = np.column_stack((-.06-.82*j, .29*(-1.)**j))
    tape = MotionBuilder(0., 7.4, strict, np.array([1., 0.])).build()
    assert passage_times(tape, np.zeros(2), np.array([1., 0.]), 0., 4.) == pytest.approx((.06, 7.34))
    assert FleetGeometry(strict).distances(strict).min() == pytest.approx(hypot(.82, .58))
    assert norm(FleetGeometry(v_template(5)).fit(strict).Z).max() > .03287
    # In this separate preformed contract the opening ends at the last exit.
    assert abs(strict[:, 1]).max() < .3 and tape.at(7.4)[:, 0].min() > 4.


def test_five_hull_strip_cut_is_embedded_in_the_online_search() -> None:
    m = mission(v_template(5), peer=1.)
    cfg = CFPConfig(enable_nonaffine_residual=False, eroded_peer_m=1.,
                    portal=Portal(12., 16., (10., 17.4), .6, 1., 7.4))
    planner, _ = run_one(m, observation(m), cfg)
    assert planner.audit.mode != "PASS_AND_RECOVER"
    assert any(c.cell == "affine V" and c.deficit_m > .415 for c in planner.audit.cuts)


@pytest.mark.parametrize("n", [3, 5])
def test_fleet_deadline_is_effective_change_not_just_packet_time(n: int) -> None:
    early, good = run_one(*gate_case(n))
    late, brake = run_one(*gate_case(n, 9.))
    optional, silence = run_one(*gate_case(n, None))
    assert early.audit.deadline_s == late.audit.deadline_s == 8.875
    assert early.audit.last_receipt_ns == 8_600_000_000
    assert early.audit.effective_split_s == pytest.approx(4.9)
    assert early.audit.mode == "PASS_AND_RECOVER" and early.audit.branch_count == 2
    assert late.audit.mode == optional.audit.mode == "PROTECTED_WAIT"
    assert late.audit.hold_from_s == 4. and late.audit.expiry_s == 30.
    assert optional.audit.no_report and brake == silence
    assert any(abs(c.deficit_m-.144) < 1e-8 for c in late.audit.cuts)
    assert not good.request_stop and not brake.request_stop
    np.testing.assert_allclose(good.velocity_en_mps, np.tile([.70, 0.], (n, 1)), atol=1e-11)
    np.testing.assert_allclose(brake.velocity_en_mps, np.tile([.665, 0.], (n, 1)), atol=1e-11)
    a, b = early.audit.reference
    assert a.same_prefix(b, 4.9)
    for path, side in zip((a, b), (-1, 1)):
        assert gate_occupancy(path, 12., 13., np.zeros(2), np.eye(2), (12., 20.), side, 1.)
    hold = late.audit.reference[0].at(np.linspace(4., 30., 50))
    assert hold[..., 0].max() < 12.
    np.testing.assert_allclose(hold.mean(1)[:, 0], 8.8, atol=1e-11)
    # A rate-only success at 8.8 cannot authorize the overly fast quintic.
    m, obs, cfg = gate_case(n, 8.6)
    mid, _ = run_one(m, obs, replace(cfg, delivery_ns=200_000_000))
    assert mid.audit.mode != "PASS_AND_RECOVER" and not mid.audit.cuts
    assert any("smooth" in text for text in mid.audit.rejections)


def test_scalar_deadlines_including_strict_interior_and_endpoints() -> None:
    q = Fraction
    assert latest_report_deadline(2, 2, 1) == q(1)
    assert latest_report_deadline(12, 2, .32) == q(71, 8)
    assert last_receipt_ns(q(71, 8), NS//5, NS//10) == 8_600_000_000
    lower = [Atom.point(0, 0, 0), Atom(0, 1, 3, 0, 1, 1), Atom.point(1, 2, 0)]
    upper = [Atom.point(0, 0, 0), Atom(0, 1, 3, 0, -1, -1), Atom.point(1, 2, .25)]
    deadline, signs, clauses = latest_split(1, 3, 1, lower, upper)
    assert deadline == q(5, 4) and signs == (1,)
    assert solve_sides(1, [c.guard for c in clauses if c.threshold < q(5, 4)]) == (1,)
    assert solve_sides(1, [c.guard for c in clauses if c.threshold < q(126, 100)]) is None
    cut = next(c for c in clauses if c.threshold == deadline)
    t, u = cut.witness(q(126, 100))
    assert q(3, 4) > max(abs(t-u), t+u-2*q(126, 100))
    with pytest.raises(ValueError):
        cut.witness(q(5, 4))
    assert latest_split(0, 2, 0, [Atom.point(0, 1, 1)], [Atom.point(1, 2, 0)])[0] is None
    assert latest_split(0, 2, 1, [Atom.point(0, 1, 1)], [Atom.point(1, 2, 0)])[0] == 2
    assert latest_split(0, 2, 1, [Atom.point(0, 1, 3)], [Atom.point(1, 1, 0)])[0] is None


@pytest.mark.parametrize("mirror", [1, -1])
def test_t8_mandatory_switch_known_fold(mirror: int) -> None:
    m, obs, cfg = t8(mirror)
    planner, command = run_one(m, obs, cfg)
    a = planner.audit
    expected = (mirror,)*3+(-mirror,)*3
    assert not command.request_stop and a.mode == "PASS_AND_RECOVER" and a.sides == expected
    assert a.side_count == 6 and a.worst_traffic_m > .009 and a.worst_bank_m > 0.
    caps = encounter_caps(m.member_ids, fold(), 4., .575, 0., 82/.575, np.zeros(2), np.eye(2),
                          np.full(3, .381+.48+.18), a.tracks)
    cuts = side_conflicts(caps, np.full(6, -2.983), np.full(6, 2.983), .32, "fixed fold")
    clauses = [cut.guards for cut in cuts]
    assert solve_sides(6, clauses+[(1, -4), (-1, 4)]) is None
    # Independent all-64 abeam-only oracle, with no SCC or continuous-cap code.
    base = np.array([mirror*T8_OFFSET*(-1)**j-y for j in (0, 1) for _, y in fold()])
    times = np.array([(T8_STATION+j*T8_SPACING-4-x)/(.575+T8_SPEED)
                      for j in (0, 1) for x, _ in fold()])
    feasible = []
    for s in product((-1, 1), repeat=6):
        if not all(s[i]*base[i]+1.477 <= 2.983 for i in range(6)):
            continue
        if all(base[i]+1.477 <= base[j]-1.477+.32*abs(times[i]-times[j])
               for i in range(6) for j in range(6) if s[i] > 0 > s[j]):
            feasible.append(s)
    assert feasible == [expected] == list(side_words(6, clauses))
    t0, t1 = max(c.end_s for c in caps[:3]), min(c.begin_s for c in caps[3:])
    assert (t0, t1) == pytest.approx((55.107421927741605, 62.09241804285806))
    peak, ramp = trapezoid(2*.8037816955246977, t1-t0, .32, .18)
    assert peak == pytest.approx(.30332062843) and ramp == pytest.approx(1.6851146024)
    path = a.reference[0]
    assert np.max(abs(path.at(np.linspace(t0, t1, 401), 1).mean(1)[:, 1])) == pytest.approx(peak)
    assert path.at(t0).mean(0)[1] == pytest.approx(mirror*.8037816955)
    assert path.at(t1).mean(0)[1] == pytest.approx(-mirror*.8037816955)


def delayed_case() -> tuple[Mission, SensorObservation, CFPConfig]:
    """Independent, fully specified two-contact instance of the T8 delayed-brake contract.

    This uses a synthetic delivered trim fix, not an archived driver or a truth label.
    The 6 m eastern extension includes undelivered late braking at any onset.
    """
    m = mission(fold(), 15.5, 34., .575, 240., 4., 38.)
    tracks = ((55., -1.12, -.64, 0.), (65., 1.035, -.64, 0.))
    obs = observation(m, 20., .575, tracks, xy=fold()+[15.5, 0.])
    cfg = CFPConfig(enable_rotation=False, enable_deformation=False, enable_speed_coord=False,
                    epsilon_p_m=.0555, epsilon_v_mps=0., delayed_braking_m=6., wait_brake_s=20.)
    return m, obs, cfg


def test_delayed_t8_bank_refuge_expiry_and_unprotected_centerline() -> None:
    m, obs, cfg = delayed_case()
    planner, command = run_one(m, obs, cfg)
    a = planner.audit
    assert not command.request_stop and a.mode == "PROTECTED_WAIT" and a.sides == (1,)
    assert a.hold_from_s == 40. and a.expiry_s == 240.
    assert a.worst_bank_m > .007 and a.worst_traffic_m > .007
    assert len(a.tracks) == 2 and all(isinstance(t, RectangleTube) for t in a.tracks)
    path = a.reference[0]
    hold = path.at([40., 80., 100., 240.])
    np.testing.assert_allclose(hold.mean(1), np.tile((21.25, 2.97575), (4, 1)), atol=1e-8)
    np.testing.assert_allclose(path.at([40., 200.], 1), 0., atol=1e-10)
    # Score a delayed realization on complete 20 ms synchronous chords. It is
    # generated here, after decide(), and never supplied as a forecast.
    t = np.arange(11_001)/50+20.
    h = np.clip(t-33.9, 0., 12.)
    area = (h*h-np.maximum(h-4., 0.)**2-np.maximum(h-8., 0.)**2)/8
    traffic = np.stack((np.array([55., 65.])[None]-.64*(t[:, None]-20.)+.59*area[:, None],
                        np.broadcast_to([-1.12, 1.035], (len(t), 2))), axis=-1)
    for j, tube in enumerate(a.tracks):
        box = tube.faces(t)
        assert np.all(traffic[:, j] >= box[:, 0]) and np.all(traffic[:, j] <= box[:, 1])
    reference = path.at(t)
    bank = reference[:, :, None]-traffic[:, None]
    axis = bank.copy()
    axis[..., 1] -= reference[..., 1].mean(1)[:, None, None]
    assert chord_distance(bank[:-1], bank[1:]).min() > .762+.48
    axis_hits = np.flatnonzero(chord_distance(axis[:-1], axis[1:]).min((1, 2)) <= .762)
    assert axis_hits.size > 0 and t[axis_hits[0]] > 40.
    disabled, stop = run_one(m, obs, replace(cfg, enable_bank_refuge=False))
    assert stop.request_stop and disabled.audit.mode == "UNRESOLVED_STOP"
    assert disabled.audit.expiry_s is None
    assert any("centreline" in text for text in disabled.audit.rejections)
    short, stop = run_one(m, obs, replace(cfg, forecast_expiry_s=239.99))
    assert stop.request_stop and "insufficient forecast" in short.audit.reason
    assert not refuge_sites(21.25, fold(), (-2.983, 2.983), np.ones(3), a.tracks, 40., 239., 240.)


def test_hidden_second_harmonic_rejected_despite_identity_fit() -> None:
    phi = np.arange(5)*2*pi/5
    nominal = 1.25*np.column_stack((np.cos(phi), np.sin(phi)))
    actual = nominal+.30*np.column_stack((np.cos(2*phi), np.sin(2*phi)))
    fleet = FleetGeometry(nominal)
    result = fleet.recovery(actual, nominal, 1.05)
    assert result.map_error < 1e-14
    assert result.residual_max_m == pytest.approx(.30)
    assert result.residual_rms_m == pytest.approx(.30)
    assert result.pair_count == 10 and result.closest_pair == (2, 3)
    assert result.min_peer_m == pytest.approx(.89882922095) and not result.ok
    assert fleet.recovery(nominal, nominal, 1.05).ok
    m = mission(nominal)
    planner, command = run_one(m, observation(m, xy=actual+[4., 0.]), CFPConfig())
    assert command.request_stop and "peer" in planner.audit.reason
    assert planner.audit.mode == "UNRESOLVED_STOP" and not planner.audit.cuts


@pytest.mark.parametrize("n", [3, 5])
def test_identical_delivered_histories_bit_exact_until_report(n: int) -> None:
    m, _, cfg = gate_case(n)
    planners = [CFPPlanner(cfg), CFPPlanner(cfg)]
    for p in planners:
        p.reset(m)
    for k in range(25):
        commands = []
        for sign, p in zip((-1, 1), planners):
            # Private choices can affect the stream only after the actual
            # disclosure. The track ID and count do not reveal a branch.
            report = sign*.4 if k == 24 else 0.
            obs = observation(m, k/5, .7, ((80., 0., 0., report),))
            commands.append(p.decide(obs))
            assert not commands[-1].request_stop
        if k < 24:
            assert commands[0] == commands[1]
            assert np.array(commands[0].velocity_en_mps).tobytes() == np.array(commands[1].velocity_en_mps).tobytes()
            assert planners[0].audit.input_digest == planners[1].audit.input_digest
    assert all(a[1] < 0 < b[1] for a, b in zip(commands[0].velocity_en_mps,
                                              commands[1].velocity_en_mps))
    assert planners[0].audit.branch_count == planners[1].audit.branch_count == 1
    missing = CFPPlanner(cfg)
    missing.reset(m)
    assert missing.decide(observation(m, 4.8, .7)).request_stop
    assert "distinguishing report" in missing.audit.reason


@pytest.mark.parametrize("n", [3, 5])
def test_every_label_permutation_and_rename_is_equivariant(n: int) -> None:
    """Exercise all 3! and 5! bindings on distinct feedback rows and a moving contact."""
    slots = triangle() if n == 3 else v_template(n)
    m = mission(slots)
    jitter = np.column_stack((np.arange(n)*.009, np.arange(n)[::-1]*.012))
    obs = observation(m, xy=slots+[4., 0.]+jitter, traffic=((35., -.15, -.57, 0.),))
    original, expected = run_one(m, obs, CFPConfig())
    assert not expected.request_stop and len(set(expected.velocity_en_mps)) == n
    assert original.audit.side_count >= n
    for perm in permutations(range(n)):
        names = tuple(f"other-{n-i}" for i in perm)
        changed = replace(m, member_ids=names, offsets_m=tuple(m.offsets_m[i] for i in perm))
        members = tuple(replace(obs.members[i], vessel_id=name) for i, name in zip(perm, names))
        new, got = run_one(changed, replace(obs, members=members), CFPConfig())
        validate_command(got, changed, 0)
        assert not got.request_stop and got.member_ids == names
        want = np.asarray(expected.velocity_en_mps)[list(perm)]
        assert np.asarray(got.velocity_en_mps).tobytes() == want.tobytes()
        assert new.audit.selected_cell == original.audit.selected_cell
        assert new.audit.sides == original.audit.sides
        assert new.audit.reference[0].controls.tobytes() == original.audit.reference[0].controls.tobytes()


class _Disclosure(Driver):
    """Evaluator-only track, hidden sign first acquired at 4.70 s and delivered at 4.80 s."""

    def sample(self, time: Array) -> tuple[Array, Array]:
        xy = np.broadcast_to(self.start, (len(time), 2)).astype(float, copy=True)
        vel = np.zeros_like(xy)
        disclosed = time >= 4.7
        xy[disclosed, 1] += self.velocity[1]*(time[disclosed]-4.7)
        vel[disclosed, 1] = self.velocity[1]
        return xy, vel


@pytest.mark.parametrize("n", [3, 5])
def test_private_world_cannot_change_wire_or_issued_loads_before_delivery(n: int) -> None:
    """Byte-exact across two full sensor, planner, tracker, mixer and RK4 histories."""
    m, _, cfg = gate_case(n)
    base = make_scenario("S1", 3_000_001 if n == 3 else 3_000_007, n, variant_index=0)
    scene = replace(base, mission=m, initial_xy=rows(stagger(n)+[7.4, 0.]),
                    sensor=SensorProfile(0., 0., 0., 0., delay_ticks=5), passage_planes=(12., 20.))
    traces = []
    for sign in (-1, 1):
        case = replace(scene, drivers=(_Disclosure((80., 0.), (0., .4*sign)),))
        planner = CFPPlanner(cfg)
        result = run_episode(case, planner, tracker=FossenTracker(), max_seconds=5.2,
                             profile=Execution(raise_policy_errors=True))
        trace = result.trace
        assert trace.exception is None and trace.stop_reason is None
        assert len(trace.commands) == len(trace.observations) == 26
        assert len(trace.dispatches) == len(trace.delivered_ids) == 52
        assert trace.observations[24].traffic[0].ground_velocity_mps.capture_ns == 4_700_000_000
        assert trace.observations[24].traffic[0].ground_velocity_mps.rx_ns == 4_800_000_000
        for k, cmd in enumerate(trace.commands):
            validate_command(cmd, m, k)
            assert decode(encode(cmd)) == cmd
        traces.append(trace)
    left, right = traces
    # Private traffic has already diverged at 4.705, before the next decision.
    assert left.traffic_xy[941, 0, 1] < 0 < right.traffic_xy[941, 0, 1]
    assert left.input_hashes[:24] == right.input_hashes[:24]
    assert left.input_hashes[24] != right.input_hashes[24]
    assert [encode(c) for c in left.commands[:24]] == [encode(c) for c in right.commands[:24]]
    assert left.commands[24] != right.commands[24]
    assert left.states[:981].tobytes() == right.states[:981].tobytes()
    for field in ("target", "raw", "correction", "applied", "issued", "prior_applied"):
        assert getattr(left, field)[:245].tobytes() == getattr(right, field)[:245].tobytes()
    np.testing.assert_allclose(left.issued[245, :, 1], -.02912, atol=1.e-12)
    np.testing.assert_allclose(right.issued[245, :, 1], .02912, atol=1.e-12)


def test_mixed_import_roots_preserve_the_harness_wire_class(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both import orders must preserve strict isinstance and framed codec checks."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from sim import harness as local_harness, scenarios as local_scenarios, wire as local_wire
    from src import cfp as local_core

    for build, run, planner, tracker, pack, unpack in (
        (local_scenarios.make_scenario, local_harness.run_episode, CFPPlanner(), FossenTracker(),
         local_wire.encode, local_wire.decode),
        (make_scenario, run_episode, local_core.CFPPlanner(), local_core.FossenTracker(), encode, decode),
    ):
        case = build("S1", 3_000_001, 3, variant_index=0)
        trace = run(case, planner, tracker=tracker, max_seconds=.4).trace
        assert trace.exception is None and trace.stop_reason is None
        assert len(trace.commands) == 2 and len(trace.delivered_ids) == 4
        for cmd in trace.commands:
            assert unpack(pack(cmd)) == cmd and not cmd.request_stop
        planner.reset(case.mission)
        stop = planner.decide(replace(trace.observations[0], traffic_coverage="unavailable"))
        assert unpack(pack(stop)) == stop and stop.request_stop


_SWITCHES = tuple(f.name for f in fields(CFPConfig) if f.name.startswith("enable_"))


@pytest.mark.parametrize("switch", _SWITCHES)
def test_independent_ablation_changes_the_intended_mechanism(switch: str) -> None:
    """Change exactly one switch per paired instance and check the affected computation."""
    assert len(_SWITCHES) == 8 and getattr(CFPConfig(), switch) is True
    with pytest.raises(ValueError, match="boolean"):
        CFPConfig(**{switch: 1})
    if switch in ("enable_rotation", "enable_uncertainty_inflation"):
        m, obs, cfg = throat()
    elif switch == "enable_causal_branching":
        m, obs, cfg = gate_case(5)
    elif switch == "enable_bank_refuge":
        m, obs, cfg = delayed_case()
    elif switch == "enable_family_cuts":
        m = mission(v_template(5), peer=1.)
        cfg = CFPConfig(enable_nonaffine_residual=False, eroded_peer_m=1., max_trials=1,
                        portal=Portal(12., 16., (10., 17.4), .6, 1., 7.4))
        obs = observation(m)
    elif switch == "enable_speed_coord":
        m = mission(triangle(), duration=46.)
        obs, cfg = observation(m), CFPConfig()
    elif switch in ("enable_nonaffine_residual", "enable_deformation"):
        slots = triangle() if switch == "enable_deformation" else v_template(5)
        top = ((0., 5.), (18., 5.), (22., 1.575), (26., 1.575), (30., 5.), (51., 5.))
        m = mission(slots, length=51., finish=46., top=top, duration=96.)
        obs, cfg = observation(m), CFPConfig(enable_rotation=False)
    else:
        pytest.fail(f"no behavioral oracle for {switch}")
    assert getattr(cfg, switch)
    on, on_cmd = run_one(m, obs, cfg)
    off, off_cmd = run_one(m, obs, replace(cfg, **{switch: False}))
    a, b = on.audit, off.audit
    for cmd, audit in ((on_cmd, a), (off_cmd, b)):
        validate_command(cmd, m, obs.decision_index)
        assert not audit.timed_out
        assert cmd.request_stop == (audit.mode == "UNRESOLVED_STOP")
        assert not cmd.request_stop or not np.any(cmd.velocity_en_mps)
    if switch == "enable_family_cuts":
        assert a.cuts and a.cuts[0].cell == "affine V" and a.tested_words == 0
        assert not b.cuts and b.tested_words == 1
        assert a.mode != "PASS_AND_RECOVER" and b.mode != "PASS_AND_RECOVER"
    elif switch == "enable_bank_refuge":
        assert a.mode == "PROTECTED_WAIT" and a.sides == (1,)
        assert off_cmd.request_stop and b.expiry_s is None
    elif switch == "enable_uncertainty_inflation":
        assert a.tracks[0].uncertainty(61.) == pytest.approx(.055)
        assert b.tracks[0].uncertainty(61.) == 0.
        assert a.tracks[0].radius_m == b.tracks[0].radius_m == .381
        assert a.mode == b.mode == "PASS_AND_RECOVER"
    else:
        assert a.mode == "PASS_AND_RECOVER" and b.mode == "PROTECTED_WAIT"
        if switch == "enable_causal_branching":
            assert a.branch_count == 2 and b.branch_count == 1 and b.no_report
        elif switch == "enable_nonaffine_residual":
            assert a.max_residual_m > .4 and b.max_residual_m < 1.e-12
            for knot in b.reference[0].times:
                assert norm(off.fleet.fit(b.reference[0].at(knot)).Z).max() < 1.e-12
        elif switch == "enable_rotation":
            assert "rotation 40" in a.selected_cell
        elif switch == "enable_speed_coord":
            assert a.completion_s < 46. and "0.84 m/s" in a.selected_cell
        elif switch == "enable_deformation":
            assert np.ptp(a.reference[0].at(28.)[:, 1]) < .5
            assert a.max_residual_m == 0.


def test_side_enumerator_matches_exhaustive_oracle_without_duplicates() -> None:
    rng = Random(74)
    for k in range(8):
        words = tuple(product((-1, 1), repeat=k))
        for _ in range(50):
            clauses = [(rng.randint(-k, k), rng.randint(-k, k)) for _ in range(rng.randrange(20))]
            expected = [w for w in words if all(
                any(g and w[abs(g)-1]*g < 0 for g in pair) for pair in clauses)]
            got = list(side_words(k, clauses))
            assert sorted(got) == expected
            assert (got[0] if got else None) == tarjan(k, clauses).sides
    # Implication chains must not grow the Python call stack.
    k = 2_000
    clauses = [(-1, 0), *((i, -(i+1)) for i in range(1, k))]
    assert list(side_words(k, clauses)) == [(1,)*k]
    assert tarjan(k, [*clauses, (k, 0)]).contradiction


@pytest.mark.parametrize("n", [3, 5])
def test_already_received_sign_is_usable_without_speculative_branches(n: int) -> None:
    m, _, cfg = gate_case(n)
    obs = observation(m, 4.8, .7, ((80., 0., 0., .4),))
    planner, cmd = run_one(m, obs, replace(cfg, enable_causal_branching=False))
    assert planner.audit.mode == "PASS_AND_RECOVER" and planner.audit.branch_count == 1
    assert all(y > 0. for x, y in cmd.velocity_en_mps)
