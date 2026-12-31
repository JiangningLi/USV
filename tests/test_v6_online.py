"""Offline field integration and independent checks of the v6 certificates."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from core.fleet_link import RealFleetLink, SimFleetLink
from core.geofence import GeofenceManager, NonconvexCorridor
from core.recorder import FormationRecorder
from core.v6_online import (D0, END_X, H0, IDS, NOMINAL, SCENARIOS, Limits, Motion,
                            V6OnlineController, closest_approach, geometry, minimum_altitude,
                            outcome, physical_shape)
from main import create_app, load_experiment_fence
from tools.benchmark_v6_field import run_case, setup_case
from tools.v6_day1_identify import OFFSETS, identify


def test_manifold_derivatives_and_handedness() -> None:
    engine = V6OnlineController()
    for theta in np.linspace(0., engine.theta_max, 81):
        q, dq, ddq = map(np.asarray, geometry(theta))
        np.testing.assert_allclose(q.sum(axis=0), 0., atol=1e-14)
        assert math.dist(q[0], q[1]) == pytest.approx(D0)
        assert math.dist(q[1], q[2]) == pytest.approx(D0)
        assert math.dist(q[0], q[2]) >= D0-1e-12
        assert minimum_altitude(q) > 2*engine.limits.E
        assert q[1, 1]-q[2, 1] >= 0.9
        h = 1e-5
        plus, minus = np.asarray(geometry(theta+h)), np.asarray(geometry(theta-h))
        np.testing.assert_allclose([dq, ddq], (plus[:2]-minus[:2])/(2*h), atol=1e-9)
    restricted = V6OnlineController(Limits(E=0.42, wake_stagger_m=0.05))
    assert restricted.theta_max < math.acos(0.05/H0)
    assert minimum_altitude(geometry(restricted.theta_max)[0]) > 0.84
    with pytest.raises(ValueError):
        Limits(delta_chi_dps=10., beta_rate_dps=6.)
    with pytest.raises(ValueError):
        Limits(speed_mps=1.16)


def test_shape_fit_and_exact_morph_velocity() -> None:
    theta = 0.65
    q, dq, _ = np.array(geometry(theta))
    matrix, spec, frob = physical_shape(q+[10., -2.])
    np.testing.assert_allclose(np.array(NOMINAL)@np.asarray(matrix).T, q, atol=1e-12)
    assert spec == pytest.approx(np.linalg.norm(np.asarray(matrix)-np.eye(2), 2))
    assert frob == pytest.approx(np.linalg.norm(np.asarray(matrix)-np.eye(2), "fro"))
    e = V6OnlineController()
    refs, _ = e._references(Motion(10., -2., theta, .55, .05, .1), (0., 0., 0.), 1., 1.15)
    np.testing.assert_allclose([(r["vx"], r["vy"]) for r in refs.values()], [.55, .05]+.1*dq)
    assert not e._references(Motion(vx=1.151), (0., 0., 0.), 0., 1.15)[0]
    assert not e._references(Motion(vx=.4), (0., 1., 0.), 0., 1.15)[0]


def test_legacy_morph_derivative_tracks_slot_motion() -> None:
    ctrl = setup_case("v6_nominal", "classic")
    ctrl.reconfigure_formation("triangle", 1.25, 4.)
    def sample(t: float) -> dict:
        return ctrl._apply_morph_refs(ctrl.mission.sample_boats(t), t)
    a, b, c = sample(1.9999), sample(2.), sample(2.0001)
    for bid in IDS:
        for key in ("x", "y"):
            assert b[bid]["v"+key] == pytest.approx((c[bid][key]-a[bid][key])/0.0002, abs=1e-7)


def test_terminal_ray_and_latched_brake() -> None:
    ctrl = setup_case("v6_nominal", "coupled_shear")
    st = ctrl.fleet.get_state("usv0")
    st.east_m, st.north_m = 23.76, 0.
    # Original displacement at the reported boundary.
    assert 0.70*0.75 - 0.30*2 == pytest.approx(-0.075)
    ctrl._dispatch_velocity_target("usv0", st, dict(x=24., y=0., yaw=0.), .5, 0., 1.15)
    b = ctrl.fleet._boats["usv0"]
    assert 23.76 < b.target_e <= 24.5
    assert b.target_yaw == pytest.approx(0.)
    e = ctrl.v6_engine
    s = {k: ctrl.fleet.get_state(k) for k in IDS}
    for bid, (x, y) in zip(IDS, NOMINAL):
        s[bid].east_m, s[bid].north_m = 23.76-1.25+x, y
    result = e.step(s, 1., .1, 40.)
    assert e.stop_latched and all(v == (0., 0.) for v in result.commands.values())
    for b in s.values():
        b.east_m -= 0.75
    assert all(v == (0., 0.) for v in e.step(s, 1.1, .1, 40.).commands.values())
    l = e.limits
    assert l.stopping_distance(.6) == pytest.approx(.6*.55+.6*1.25+.36/1.1+.08)


def test_backup_recheck_and_finite_interval_collision() -> None:
    assert closest_approach((-3., 1.), (2., 1.)) == pytest.approx(1.)
    assert closest_approach((1., 1.), (1., 1.)) == pytest.approx(math.sqrt(2))
    ctrl = setup_case("v6_nominal", "coupled_shear")
    s = {k: ctrl.fleet.get_state(k) for k in IDS}
    e = ctrl.v6_engine
    # Nominal motion would exceed the speed limit. A stationary continuation is valid.
    e.motion = Motion(vx=1.4)
    d = e.step(s, 1., .1, 45.)
    assert d.status == "RUNNING" and e.telemetry["backup_active"]
    assert all(v == (0., 0.) for v in d.commands.values())
    s["usv0"].east_m, s["usv0"].speed_mps = 23.76, 0.7
    d = e.step(s, 1.1, .1, 45.)
    assert d.status == "ABORTED" and e.telemetry["brake_m"] < 0


def test_no_future_intruder_input_and_latched_side() -> None:
    a = setup_case("v6_head_on", "coupled_shear")
    b = setup_case("v6_oblique", "coupled_shear")
    assert a.mission.boat_tracks == b.mission.boat_tracks
    b = setup_case("v6_head_on", "coupled_shear")
    for p in b.mission.intruder_track[2:]:
        p.update(x=-900., y=200.)
    for ctrl in (a, b):
        assert ctrl.start_mission(False)[0]
        with patch.object(ctrl.mission, "sample_intruder", wraps=ctrl.mission.sample_intruder) as sample:
            ctrl.step_sync(.1)
            sample.assert_called_once_with(.1)
    assert a._last_dispatched_vel == b._last_dispatched_vel
    states = a.fleet.get_states()
    intr = states["usv3"]
    boats = [states[k] for k in IDS]
    e = a.v6_engine
    intr.east_m = 14.
    e._encounter(boats, intr)
    assert e.side == -1
    intr.north_m, intr.east_m = -1.2, 1.9
    e._encounter(boats, intr)
    assert e.side == -1
    intr.east_m = -1.
    e._encounter(boats, intr)
    assert not e.side and e.cleared


def test_staging_rc_and_rejected_telemetry() -> None:
    ctrl = setup_case("v6_head_on", "coupled_shear")
    boat = ctrl.fleet._boats["usv1"]
    boat.state.speed_mps = 0.4
    assert not ctrl.start_mission(False)[0]
    boat.state.speed_mps = 0.
    assert ctrl.stage_mission(auto_start=True)[0]
    ctrl.step_sync(.1)
    assert ctrl.state == "RUNNING"
    ctrl.fleet.sim_set_rc("usv1", ch5=1501)
    ctrl.step_sync(.1)
    assert ctrl.state == "PAUSED_BY_RC"
    assert all(b.cmd_type == "hold" for b in ctrl.fleet._boats.values())
    ctrl.fleet.sim_set_rc("usv1", ch5=1951)
    assert ctrl.start_mission(False)[0]
    ctrl.fleet._boats["usv3"].state.link_age_s = 0.8
    ctrl.step_sync(.1)
    assert ctrl.state == "ABORTED" and ctrl.metrics["v6_online"]["stale"]
    ctrl.stop_mission()
    assert not ctrl.v6_engine.stop_latched and not ctrl.v6_engine.telemetry


def test_completion_requires_measured_recovery_and_stop() -> None:
    args = dict(aborted=False, expired=True, progress=True, slots=True, stopped=True, recovered=True)
    assert outcome(**args) == "COMPLETED"
    assert outcome(**dict(args, aborted=True)) == "ABORTED"
    for key in ("slots", "progress", "stopped"):
        assert outcome(**dict(args, **{key: False})) == "TIMEOUT"
    assert outcome(**dict(args, recovered=False)) == "UNRECOVERED"
    ctrl = setup_case("v6_nominal", "coupled_shear")
    e = ctrl.v6_engine
    s = {k: ctrl.fleet.get_state(k) for k in IDS}
    for bid, (x, y) in zip(IDS, NOMINAL):
        s[bid].east_m, s[bid].north_m = END_X+x, y
    assert e.step(s, 35., .1, 44.).status == "RUNNING"
    assert e.step(s, 36.9, .1, 44.).status == "RUNNING"
    assert e.step(s, 37., .1, 44.).status == "COMPLETED"


def test_usv3_lookahead_and_current() -> None:
    c = setup_case("v6_oblique", "coupled_shear")
    st = c.fleet.get_state("usv3")
    c._drive_intruder(st, dict(x=st.east_m, y=st.north_m, speed=.2, vx=0., vy=.2, yaw=math.pi/2))
    b = c.fleet._boats["usv3"]
    assert b.target_n-st.north_m == pytest.approx(.75)
    with patch.object(b.model, "step", wraps=b.model.step) as step:
        c.fleet.step_once(.02)
        assert step.call_args.args[3] is c.fleet.hydro_env


def test_nonconvex_notch_and_saved_fence_lock(tmp_path: Path) -> None:
    points = [(0, 0), (8, 0), (8, 6), (5, 6), (5, 3), (3, 3), (3, 6), (0, 6)]
    c = NonconvexCorridor(points, .25)
    assert not c.check_point(4., 4.)[0]
    assert not c.contains_segment((1., 4.), (7., 4.))
    assert c.contains_segment((1., 2.), (7., 2.))
    cfg = setup_case("v6_nominal", "classic").cfg
    path = tmp_path/"stale.json"
    gf = GeofenceManager()
    gf.set_from_polygon(points, .25)
    assert gf.check_point(4., 4.)[0]
    gf.save_to_file(str(path), 44., 42.)
    assert load_experiment_fence(cfg, gf, str(path)) is None
    assert gf.check_point(24.5, 3.5)[0] and not gf.check_point(24.51, 0.)[0]


def test_gcs_v6_mode_and_locked_experiment(tmp_path: Path) -> None:
    ctrl = setup_case("v6_head_on", "classic")
    client = create_app(str(tmp_path), ctrl.cfg, ctrl.fleet, ctrl.mission, ctrl.geofence, ctrl,
                        FormationRecorder(str(tmp_path/"records"))).test_client()
    response = client.post("/api/controller/params", json={"controller_mode": "v6_online"})
    assert response.status_code == 200
    assert client.post("/api/geofence/config", json={"margin_m": 2.}).status_code == 400
    assert ctrl.geofence.margin_m == 0.5
    assert client.post("/api/mission/preset", json={"preset": "v6_oblique"}).status_code == 200
    assert ctrl.fleet.get_state("usv3").north_m == pytest.approx(-1.85)
    assert ctrl.start_mission(False)[0]
    assert client.post("/api/controller/params", json={"controller_mode": "classic"}).status_code == 400
    ctrl.step_sync(.1)
    snap = client.get("/api/state").get_json()["data"]
    assert snap["metrics"]["v6_online"]["status"] == "RUNNING"


def test_virtual_link_delay_loss_and_hold_cancel() -> None:
    cfg = setup_case("v6_nominal", "coupled_shear").cfg
    def replay() -> list:
        f = SimFleetLink(cfg, virtual_clock_sim=True)
        f.set_disturbances(dict(comm_delay_ms=200))
        f.send_goto("usv0", 10., 0., .5, 0.)
        for _ in range(10):
            f.step_once(.02)
        assert f._boats["usv0"].cmd_type == "hold"
        f.step_once(.02)
        assert f._boats["usv0"].cmd_type == "goto"
        f.set_disturbances(dict(packet_loss_pct=40))
        observations = []
        for k in range(40):
            f.send_goto("usv0", 10.+k, 0., .7, 0.)
            for _ in range(5):
                f.step_once(.02)
            observations.append((f.get_state("usv0").link_age_s, f._boats["usv0"].target_e))
        f.send_hold("usv0")
        assert not f._boats["usv0"].cmd_queue
        return observations
    a = replay()
    assert a == replay()
    assert max(age for age, _ in a) > .3


def test_recorder_and_real_ack(tmp_path: Path) -> None:
    c = setup_case("v6_head_on", "coupled_shear")
    c.recorder = FormationRecorder(str(tmp_path))
    assert c.start_mission()[0]
    for _ in range(8):
        c.step_sync(.1)
        for _ in range(5):
            c.fleet.step_once(.02)
    c.stop_mission()
    with next(tmp_path.glob("*.csv")).open() as f:
        r = list(csv.DictReader(f))[-1]
    for k in ("theta", "theta_dot", "A_hat_spec", "A_hat_frob", "peer_m", "intruder_m",
              "fence_m", "backup_active", "solve_ms"):
        assert r["v6_"+k]
    assert float(r["usv0_command_ts"]) == pytest.approx(.6)
    assert float(r["usv0_ack_speed_mps"]) >= .2
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["telemetry"]["command_ts"]
    st = c.fleet.get_state("usv0")
    RealFleetLink._read_health(st, {"sent_speed_mps": .7})
    assert st.ack_speed_mps == .7
    RealFleetLink._read_health(st, {"sent_speed_mps": -1})
    assert st.ack_speed_mps is None


def test_day1_offline_identification(tmp_path: Path) -> None:
    path = tmp_path/"synthetic.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sim_time_s"]+["usv1_"+k for k in ("e", "n", "ref_e", "ref_n", "spd", "yaw",
                   "yaw_rate_dps", "vx_mps", "vy_mps", "command_speed_mps", "command_yaw_rad", "command_ts")])
        x = v = 0.
        u = [value for value in (0., .3, .5, .7, .9, 0.) for _ in range(30)]
        for k, cmd in enumerate(u):
            w.writerow([k/10, x, 0., x, .01, v, 0., 0., v, 0., cmd, 0., k/10])
            v += (u[max(0, k-2)]*.95-v)*(1-math.exp(-.1/.45))
            x += .1*v
    result = identify("usv1", path, path, {k: path for k in OFFSETS})
    assert result["T"] == pytest.approx(.45)
    assert result["d0"] == pytest.approx(.2)
    assert result["gamma"] == pytest.approx(.95)
    assert result["E"] == pytest.approx(.01)
    assert result["braking"][0]["distance_m"] > 0
    assert len(result["wake_by_offset_m"]) == 3


@pytest.mark.parametrize("case", SCENARIOS)
def test_6dof_closed_loop(case: str) -> None:
    r = run_case(case, "coupled_shear")
    assert r["state"] == "COMPLETED" and not r["collision"]
    assert r["recovered"] and r["arrival"] and r["stopped_at_hold"]
    assert r["brake_m"] > 0 and r["reversals"] == 0
    assert r["yaw_dps"] < 45 and r["speed_mps"] <= 1.15
    assert r["peer_m"] > 0 and r["wall_m"] > 0
    if case != "v6_nominal":
        assert r["intruder_m"] > .48 and r["max_theta"] > 1.
    assert min(r["barriers"].values()) >= 0
    assert 0 < r["solve_p95_ms"] < 1.5
    assert 0 < r["tick_p95_ms"] < 1.5
