"""Unit and 6-DOF closed-loop integration tests for the v4 Three-Pillar Online Controller."""

import copy
import csv
import math
import os
import random
import tempfile
import unittest

import numpy as np

from core.fleet_link import BoatState, SimFleetLink
from core.formation_controller import FormationController
from core.geofence import GeofenceManager
from core.mission_loader import MissionManager
from core.recorder import FormationRecorder
from core.v4_online_controller import (
    V4CooperativeBSplineMPC,
    V4ExactKKTVelocitySafetyFilter,
    V4OnlineFormationController,
    V4SpatialArrayDriftEstimator,
    _response,
    _rollout,
    solve_exact_kkt_2d_box_qp,
)
from main import create_app, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class V4PillarMathTests(unittest.TestCase):
    def test_spatial_array_shear_observability_and_div0(self):
        est = V4SpatialArrayDriftEstimator(speed_tau_s=0.45)
        # True divergence-free shear: G = [[0.03, 0.08], [-0.04, -0.03]]
        g_true = np.array([[0.03, 0.08], [-0.04, -0.03]], dtype=np.float64)
        c0 = np.array([0.12, -0.06], dtype=np.float64)
        pts = {
            "usv0": np.array([2.0, 0.0]),
            "usv1": np.array([0.5, 1.3]),
            "usv2": np.array([0.5, -1.3]),
        }
        v_cmd = {bid: (0.50, 0.0) for bid in pts}
        dt = 0.10
        for step in range(45):
            states = {}
            for bid, p in pts.items():
                drift = c0 + g_true @ p
                vg = np.array(v_cmd[bid]) + drift
                pts[bid] = p + vg * dt
                states[bid] = BoatState(
                    boat_id=bid, name=bid, boat_label=bid, role="formation",
                    source_mode="sim", color="#fff", hull_radius_m=0.38,
                    connected=True, east_m=float(pts[bid][0]), north_m=float(pts[bid][1]),
                    vx_mps=float(vg[0]), vy_mps=float(vg[1]),
                )
            est.update(dt, ("usv0", "usv1", "usv2"), states, v_cmd)

        # Trace-free by construction and strictly positive spatial-array observability
        g_est = np.array([[est.g1, est.g2], [est.g3, -est.g1]], dtype=np.float64)
        self.assertAlmostEqual(float(np.trace(g_est)), 0.0, places=12)
        self.assertGreater(est.sigma_min, 1.0)
        # Estimated cross-track shear g2 has correct sign and tracks true gradient
        self.assertGreater(est.g2, 0.02)
        # Drift estimate tracks true drift closely
        ce0, cn0 = est.get_boat_drift("usv0")
        true_c0 = c0 + g_true @ pts["usv0"]
        self.assertLess(math.hypot(ce0 - true_c0[0], cn0 - true_c0[1]), 0.15)

    def test_shear_window_matches_dense_ridge_and_centered_covariance(self) -> None:
        est = V4SpatialArrayDriftEstimator(window_frames=4, crlb_gamma=0.0)
        points = np.array([[0.0, 0.0], [1.2, 0.4], [-0.8, 1.5]])
        flow = np.array([[0.03, 0.02], [-0.04, -0.03]])
        for k in range(12):
            xy = points * (1.0 + 0.1 * k)
            est._fit_shear(np.column_stack((xy, xy @ flow.T)).tolist(), 0.06)
        # Rebuild just the four retained frames via the dense design matrices.
        gram, centered, rhs = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3)
        for k in range(8, 12):
            xy = points * (1.0 + 0.1 * k)
            decay = 0.85 ** (11 - k)
            for x, y in xy - xy.mean(axis=0):
                design = np.array([[x, y, 0], [-y, 0, x]])
                centered += decay * design.T @ design
            for i, j in ((0, 1), (0, 2), (1, 2)):
                x, y = xy[i] - xy[j]
                design = np.array([[x, y, 0], [-y, 0, x]])
                w = decay * np.clip((x*x + y*y) / 4, 0.15, 2.5)
                gram += w * design.T @ design
                rhs += w * design.T @ flow @ (xy[i] - xy[j])
        g = np.linalg.solve(gram + 3.5 * np.eye(3), rhs)
        cov = (0.06 * 0.45) ** 2 * np.linalg.inv(centered + 0.05 * np.eye(3))
        self.assertAlmostEqual(est.crlb_frob ** 2, np.trace(cov) + cov[0, 0])
        self.assertAlmostEqual(est.sigma_min ** 2, np.linalg.eigvalsh(gram)[0])
        np.testing.assert_allclose([est.g1, est.g2, est.g3], g * est.crlb_shrinkage, atol=1e-12)
        est.reset()
        np.testing.assert_array_equal(est._moments, np.zeros(9))

    def test_condensed_rollout_matches_saturated_time_steps(self) -> None:
        rng = np.random.default_rng(42)
        horizon, dt, tau, kp = 15, 0.20, 0.45, 0.80
        response, basis, jac = _response(horizon, dt, kp, tau)
        inputs = rng.normal(size=(4, horizon + 2, 2))
        drift = rng.normal(scale=0.12, size=(4, 2))
        knots = rng.normal(size=(4, 2, 2))
        shifted = inputs.copy()
        shifted[:, 2:] += basis @ knots
        np.testing.assert_allclose(response @ shifted, response @ inputs + jac @ knots, atol=1e-12)
        for speed in (0.65, 100.0):
            x, v = shifted[:, 0].copy(), shifted[:, 1].copy()
            expected = []
            for k in range(horizon):
                cmd = shifted[:, k + 2] - kp * x - drift
                cmd /= np.maximum(1.0, np.linalg.norm(cmd, axis=1, keepdims=True) / speed)
                v += (1.0 - math.exp(-dt / tau)) * (cmd + drift - v)
                x += dt * v
                expected.append(x.copy())
            np.testing.assert_allclose(
                _rollout(shifted, response, drift, kp, speed), np.stack(expected, axis=1), atol=1e-12
            )

    def test_kkt_parallel_conflict_weighting_and_three_way_tie(self) -> None:
        lo, hi = (-1.0, -1.0), (1.0, 1.0)
        # x >= 0.8 and x <= -0.2 tie at x=0.3. The raw y is still optimal.
        q = solve_exact_kkt_2d_box_qp((0.9, 0.4), lo, hi, [(2, 0, 1.6), (-1, 0, 0.2)])
        np.testing.assert_allclose(q, (0.3, 0.4, 0.5), atol=1e-12)
        q = solve_exact_kkt_2d_box_qp((0, 0), lo, hi, [(1, 1, 1)], w_diag=(4, 1))
        np.testing.assert_allclose(q, (0.2, 0.8, 0), atol=1e-12)
        rows = [(1, 0, 0.5), (0, 1, 0.2), (-1, -1, 0.3 * math.sqrt(2) - 0.1)]
        q = solve_exact_kkt_2d_box_qp((0.9, 0.1), lo, hi, rows)
        np.testing.assert_allclose(q, (0.2, -0.1, 0.3), atol=1e-12)

    def test_common_epoch_duplicate_gps_does_not_slow_crossing(self) -> None:
        engine = V4OnlineFormationController(control_hz=20)
        state = BoatState("usv3", "crossing", "2", "intruder", "real", "red",
                          connected=True, vx_mps=-0.5, vy_mps=0.3, vel_enu_valid=True,
                          gps_seq=42, gps_stamp_s=10.0)
        for _ in range(2):
            engine.estimator.update(0.05, [], {"usv3": state}, {})
        self.assertEqual(engine.estimator.intr_vel, (-0.5, 0.3))
        state.east_m, state.north_m = -0.05, 0.03
        state.gps_seq, state.gps_stamp_s = 43, 10.1
        engine.estimator.update(0.05, [], {"usv3": state}, {})
        np.testing.assert_allclose(engine.estimator.intr_vel, (-0.5, 0.3))

    def test_encounter_side_survives_noisy_cpa_then_releases(self) -> None:
        mpc = V4CooperativeBSplineMPC()
        r = np.array([-2.0, 0.0])
        path = np.column_stack((np.linspace(-1.8, 1.0, 15), np.full(15, 0.2)))
        first = mpc._encounter("boat", r, path, 1.5, 0.4, 0.45)
        path[:, 1] *= -1
        second = mpc._encounter("boat", r, path, 1.5, 0.4, 0.45)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)
        self.assertIsNone(mpc._encounter("boat", r, path + (0, 4), 1.5, 0.4, 0.45))
        self.assertNotIn("boat", mpc.sides)

    def test_exact_kkt_2d_box_qp_and_zero_curvature_violations(self):
        # 1) Feasible multi-contact intersection inside box
        q0, q1, s = solve_exact_kkt_2d_box_qp(
            q_raw=(0.0, 0.0),
            q_lo=(-1.0, -1.0),
            q_hi=(1.0, 1.0),
            constraints=[(1.0, 0.0, 0.4), (0.0, 1.0, 0.3)],
        )
        self.assertAlmostEqual(s, 0.0, places=10)
        self.assertAlmostEqual(q0, 0.4, places=10)
        self.assertAlmostEqual(q1, 0.3, places=10)

        # 2) Conflicting infeasible half-spaces -> exact minimax slack s* = 0.25 at midpoint x=0
        q0_c, q1_c, s_c = solve_exact_kkt_2d_box_qp(
            q_raw=(0.0, 0.0),
            q_lo=(-1.0, -1.0),
            q_hi=(1.0, 1.0),
            constraints=[(1.0, 0.0, 0.25), (-1.0, 0.0, 0.25)],
        )
        self.assertAlmostEqual(s_c, 0.25, places=10)
        self.assertAlmostEqual(q0_c, 0.0, places=10)

        # 3) 200 adversarial alternating ticks -> strictly 0 curvature violations & returns to zero-lock
        sf = V4ExactKKTVelocitySafetyFilter(dt=0.10, j_max_mps3=1.80, d_cap_mps=0.55)
        for k in range(200):
            if k < 80:
                sgn = 1.0 if (k // 15) % 2 == 0 else -1.0
                bars = [(sgn, 0.2 * sgn, 0.45)]
            else:
                bars = []
            sf.filter_velocity("usv0", (0.5, 0.0), max_speed=1.15, barriers=bars, dt=0.10)
        self.assertEqual(sf.curvature_violations, 0)
        self.assertAlmostEqual(sf._mem["usv0"].d_m1_e, 0.0, places=6)
        self.assertAlmostEqual(sf._mem["usv0"].d_m1_n, 0.0, places=6)


class V4ClosedLoop6DOFTests(unittest.TestCase):
    def _run_scenario(
        self, rel_csv: str, tracking_mode: str = "online_avoid", current_e: float = 0.0,
        current_n: float = 0.0, controller_mode: str = "v4_online",
    ):
        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        mission = MissionManager(float(cfg["origin"]["lat"]), float(cfg["origin"]["lon"]))
        mission.load_waypoints_csv_file(os.path.join(ROOT, rel_csv), mode="auto")
        mission.update_transform({"tracking_mode": tracking_mode})

        geofence = GeofenceManager(default_margin_m=0.5)
        geofence.set_from_polygon([(0.0, -2.5), (25.0, -2.5), (25.0, 2.5), (0.0, 2.5)], margin_m=0.5, source="test")
        fleet = SimFleetLink(copy.deepcopy(cfg))
        fleet.set_disturbances({
            "current_e_mps": current_e,
            "current_n_mps": current_n,
            "gps_noise_m": 0.02,
            "comm_delay_ms": 0.0,
            "packet_loss_pct": 0.0,
        })
        with tempfile.TemporaryDirectory() as tmp:
            rec = FormationRecorder(tmp)
            ctrl = FormationController(cfg, fleet, mission, geofence, recorder=rec)
            ctrl.update_params({"controller_mode": controller_mode})
            starts = mission.get_start_positions()
            pos = {bid: (p["x"], p["y"], p["yaw"]) for bid, p in starts.items()}
            if mission.intruder_track:
                p0 = mission.intruder_track[0]
                pos["usv3"] = (p0["x"], p0["y"], p0["yaw"])
            fleet.sim_teleport(pos)
            ok, reason = ctrl.start_mission(auto_record=True)
            self.assertTrue(ok, reason)

            solve_times = []
            max_steps = int(mission.duration_s / 0.1) + 12
            for _ in range(max_steps):
                if ctrl.state != "RUNNING":
                    break
                ctrl.step_sync(0.1)
                solve_times.append(float(ctrl.v4_engine.last_solve_ms))
                fleet.step_once(0.05)
                fleet.step_once(0.05)

            csv_files = [f for f in os.listdir(tmp) if f.endswith(".csv")]
            self.assertEqual(len(csv_files), 1)
            with open(os.path.join(tmp, csv_files[0]), "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            return ctrl, rows, solve_times

    def test_v4_online_s1_head_on_and_current_rejection(self):
        ctrl, rows, solve_times = self._run_scenario(
            "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv",
            tracking_mode="online_avoid",
            current_e=-0.12,
            current_n=0.10,
        )
        self.assertEqual(ctrl.state, "COMPLETED")
        self.assertEqual(ctrl.v4_engine.safety_filter.curvature_violations, 0)
        self.assertGreater(ctrl.metrics["run_min_inter_usv_m"], 0.85)
        self.assertGreater(ctrl.metrics["run_min_obstacle_clearance_m"], 0.0)
        self.assertGreater(ctrl.metrics["run_min_wall_clearance_m"], 0.0)
        self.assertGreater(ctrl.v4_engine.estimator.sigma_min, 0.5)
        self.assertLess(float(np.median(solve_times)), 25.0)
        # Verify v4 telemetry columns persisted to CSV
        self.assertGreater(len(rows), 10)
        np.testing.assert_allclose(np.diff([float(r["sim_time_s"]) for r in rows]), 0.1, atol=1e-6)
        self.assertEqual(rows[-1]["controller_mode"], "v4_online")
        self.assertIn("v4_sigma_min", rows[-1])
        self.assertIn("usv0_chat_e", rows[-1])

    def test_classic_shadow_and_drift_ablation_recording(self) -> None:
        route = "data/field_trial_5x25m/csv/formation_only_no_intruder/formation_3usv_50hz.csv"
        for mode in ("classic", "v4_a1_drift"):
            with self.subTest(mode=mode):
                ctrl, rows, times = self._run_scenario(route, current_n=0.14, controller_mode=mode)
                self.assertEqual(ctrl.state, "COMPLETED")
                self.assertEqual(rows[-1]["controller_mode"], mode)
                self.assertGreater(float(rows[-1]["v4_sigma_min"]), 0.0)
                self.assertTrue(any(float(row["usv0_chat_n"]) != 0.0 for row in rows))
                if mode == "classic":
                    self.assertEqual(max(times), 0.0)
                else:
                    self.assertGreater(max(times), 0.0)
                    self.assertEqual(ctrl.v4_engine.get_telemetry()["G_div0"], [0.0] * 3)

    def test_s3_online_clearance_and_latency(self) -> None:
        from tools.benchmark_v4_vs_classic import CASES, run_case
        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        case = next(row[1:] for row in CASES if row[0] == "S3_Online_Cur")
        self.addCleanup(random.setstate, random.getstate())
        for hz, seed in ((10, 1218), (10, 2), (20, 11), (20, 1218)):
            with self.subTest(hz=hz, seed=seed):
                cfg["controller"]["control_hz"] = hz
                random.seed(seed)
                result = run_case(cfg, *case, "v4_online")
                self.assertEqual(result["state"], "COMPLETED")
                self.assertGreater(result["min_obs"], 0.40)
                self.assertLess(result["min_obs"], 100.0)  # a missing contact reports 999
                self.assertGreater(result["min_peer"], 1.00)
                self.assertGreater(result["min_wall"], 0.0)
                self.assertEqual(result["viol"], 0)
                self.assertLess(result["rmse"], 0.50)
                self.assertGreater(result["p50_ms"], 0.0)
                self.assertLess(result["p50_ms"], 0.8)
                self.assertLess(result["p95_ms"], 3.0)

    def test_api_switches_controller_mode_cleanly(self):
        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        mission = MissionManager(float(cfg["origin"]["lat"]), float(cfg["origin"]["lon"]))
        geofence = GeofenceManager(default_margin_m=0.5)
        fleet = SimFleetLink(copy.deepcopy(cfg))
        with tempfile.TemporaryDirectory() as tmp:
            rec = FormationRecorder(tmp)
            ctrl = FormationController(cfg, fleet, mission, geofence, recorder=rec)
            app = create_app(ROOT, cfg, fleet, mission, geofence, ctrl, rec)
            client = app.test_client()
            for mode in ("v4_a1_drift", "v4_online", "classic"):
                resp = client.post("/api/controller/params", json={"controller_mode": mode})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(ctrl.controller_mode, mode)
            st = client.get("/api/state").get_json()["data"]
            self.assertIn("v4_online", st["metrics"])
            self.assertIn("crlb_frob", st["metrics"]["v4_online"])

    def test_real_fleet_link_preserves_earth_frame_lateral_drift(self):
        from core.fleet_link import RealFleetLink
        cfg = load_config(os.path.join(ROOT, "config.yaml"))
        rlink = RealFleetLink(copy.deepcopy(cfg))
        st = rlink.get_state("usv0")
        assert st is not None
        # Boat bow faces North (compass heading 0 deg -> ENU yaw = +pi/2), while true GPS velocity drifts East (+0.35 m/s)!
        rlink._apply_rx_telemetry("usv0", st, {
            "fc_connected": True,
            "mode": "GUIDED",
            "armed": True,
            "lat": float(cfg["origin"]["lat"]) + 1e-5,
            "lon": float(cfg["origin"]["lon"]) + 1e-5,
            "heading_deg": 0.0,
            "speed_mps": 0.80,
            "vx_enu_mps": 0.35,
            "vy_enu_mps": 0.72,
            "vel_valid": True,
            "gps_stamp_s": 1735500000.5,
            "gps_seq": 42,
            "imu_r_radps": 0.12,
        })
        self.assertTrue(st.vel_enu_valid)
        self.assertAlmostEqual(st.vx_mps, 0.35, places=4)
        self.assertAlmostEqual(st.vy_mps, 0.72, places=4)
        self.assertEqual(st.gps_seq, 42)
        self.assertAlmostEqual(st.imu_r_radps, 0.12, places=4)

    def test_single_hull_calibration_utility(self):
        from pathlib import Path
        from tools.calibrate_single_hull import calibrate_hull_from_csv
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cal.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sim_time_s", "state", "usv0_e", "usv0_n", "usv0_ref_e", "usv0_ref_n"])
                e, n, re, rn, v = 0.0, 0.0, 0.0, 0.0, 0.0
                for k in range(60):
                    t = k * 0.1
                    v_ref = 0.50 if k >= 10 else 0.0
                    re += v_ref * 0.1
                    v += (1.0 - math.exp(-0.1 / 0.45)) * (v_ref - v)
                    e += v * 0.1
                    w.writerow([round(t, 2), "RUNNING", round(e, 4), round(n, 4), round(re, 4), round(rn, 4)])
            res = calibrate_hull_from_csv(p, "usv0")
            self.assertTrue(res["go_gate_pass"])
            self.assertLessEqual(res["rmse_val_mps"], 0.05)


if __name__ == "__main__":
    unittest.main()
