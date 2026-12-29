"""离线观察当前行为。禁止创建网络套接字，无需开船。用 usv_formation 的虚拟环境运行。"""
import sys
import unittest
import math
from unittest.mock import MagicMock
import shutil
import random
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import FormationRecorder, FormationController, GeofenceManager, MissionManager, RealFleetLink, create_app, load_config
from tools import benchmark_runner
from core.geo import enu_to_latlon, latlon_to_enu


def fixture():
    cfg = load_config(ROOT / 'config.yaml')
    for boat in cfg['fleet'].values():
        boat['mode'] = 'real'
    cfg['data'].update(uploads_dir='uploads', tile_cache_dir='tiles')
    mission = MissionManager(cfg['origin']['lat'], cfg['origin']['lon'])
    mission.load_waypoints_csv_file(str(ROOT / benchmark_runner.SCENARIOS[1][2]), mode='auto')
    fence = GeofenceManager()
    fence.set_from_polygon([(0, -2.5), (25, -2.5), (25, 2.5), (0, 2.5)], margin_m=0.5)
    link = RealFleetLink(cfg)  # 只构造状态容器，不启动收发线程
    link.sent = []
    link._send_udp = lambda bid, payload: link.sent.append((bid, payload['cmd']))
    starts = dict(mission.get_start_positions(), usv3=mission.intruder_track[0])
    for bid, boat in link._states.items():
        boat.last_rx_ts = time.time()
        boat.armed, boat.mode, boat.gps_fix = True, 'GUIDED', 3
        boat.fc_connected, boat.fc_mode = True, 'GUIDED'
        boat.battery_v = 12.5
        boat.fc_age_s = boat.gps_age_s = boat.heading_age_s = 0.0
        boat.rc_ch5, boat.rc_ch6 = 1951, 1051
        boat.hdop, boat.satellites = 0.9, 16
        boat.east_m, boat.north_m = starts[bid]['x'], starts[bid]['y']
    return FormationController(cfg, link, mission, fence)


class OfflineCase(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket", side_effect=AssertionError("离线测试禁止联网"))
        guard.start()
        self.addCleanup(guard.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)


class ControlTests(OfflineCase):
    def setUp(self):
        super().setUp()
        self.c = fixture()
        self.boats = self.c.fleet._states

    def test_stage_only_and_rc_takeover(self):
        c = self.c
        st = self.boats["usv1"]
        st.east_m += 2
        self.assertTrue(c.stage_mission()[0])
        c.step_sync(.1)
        self.assertEqual(c.state, "STAGING")
        self.assertEqual([cmd for _, cmd in c.fleet.sent], ["goto_global"] * 4)
        st.rc_ch5 = 1500
        c.step_sync(.1)
        st.rc_ch5 = 1951
        c.step_sync(.1)
        self.assertEqual(c.state, "PAUSED_BY_RC")
        self.assertTrue(c.start_mission(False)[0])
        self.assertEqual(c.state, "STAGING")
        st.east_m -= 2
        c.step_sync(.1)
        c.step_sync(.1)
        self.assertEqual(c.state, "STAGED")
        self.assertTrue(c.metrics["staging_ready"])
        st.east_m += 2
        self.assertFalse(c.start_mission(False)[0])

    def test_explicit_auto_start(self):
        self.assertTrue(self.c.stage_mission(True)[0])
        self.c.step_sync(.1)
        self.assertEqual(self.c.state, "RUNNING")

    def test_preflight_rejects_unhealthy_participant(self):
        st = self.boats["usv3"]
        for key, value in (("fc_connected", False), ("gps_fix", 2), ("fc_age_s", 3),
                           ("gps_age_s", 3), ("heading_age_s", 3), ("rtt_ms", 850),
                           ("battery_v", 0), ("rc_ch5", 1500), ("rc_ch6", 0), ("last_rx_ts", 0)):
            with self.subTest(key=key), patch.object(st, key, value):
                self.assertFalse(self.c.get_preflight_check()["ready"])
                self.assertFalse(self.c.start_mission(False)[0])
        self.c.geofence.enabled = False
        self.assertFalse(self.c.start_mission(False)[0])

    def test_all_participants_monitored(self):
        for bid, key, value in (("usv0", "gps_fix", 1), ("usv3", "battery_v", 9),
                                ("usv3", "last_rx_ts", 0), ("usv3", "north_m", 9),
                                ("usv1", "fc_connected", False)):
            with self.subTest(bid=bid, key=key):
                c = fixture()
                self.assertTrue(c.start_mission(False)[0])
                setattr(c.fleet._states[bid], key, value)
                c.step_sync(.1)
                self.assertEqual(c.state, "EMERGENCY_HOLD")
                self.assertEqual([cmd for _, cmd in c.fleet.sent], ["hold"] * 4)
                self.assertFalse(c.start_mission(False)[0])

    def test_no_targets_after_isolation(self):
        c = self.c
        c.fault_policy = "single_hold_degrade"
        self.assertTrue(c.start_mission(False)[0])
        self.boats["usv3"].battery_v = 9
        for _ in range(3):
            c.step_sync(.1)
        self.assertEqual(c.state, "RUNNING")
        self.assertIn(("usv3", "hold"), c.fleet.sent)
        self.assertNotIn(("usv3", "goto_global"), c.fleet.sent)

    def test_full_track_validation(self):
        c = self.c
        c.mission.intruder_track[1]["y"] = 8
        c.mission.boat_tracks["usv0"][1]["y"] = 8
        self.assertEqual(c.validate_plan(True)["num_outside"], 2)
        self.assertFalse(c.get_preflight_check()["ready"])
        self.assertFalse(c.start_mission(False)[0])

    def test_real_boat_outside_site(self):
        self.boats["usv3"].east_m = 1000
        self.assertFalse(self.c.get_preflight_check()["ready"])
        self.assertFalse(self.c.stage_mission()[0])
        self.assertFalse(self.c.return_to_dock()[0])

    def test_target_constrained_to_margin(self):
        gf = self.c.geofence
        self.assertEqual(gf.constrain_target(10, 1), (10, 1))
        for point in ((100, 0), (-10, -10), (10, 7)):
            self.assertTrue(gf.check_point(*gf.constrain_target(*point))[0])

    def test_return_and_pause(self):
        c = self.c
        self.assertTrue(c.return_to_dock()[0])
        self.assertEqual(c.geofence.validate_points(list(c.dock_slots.values()))["num_outside"], 0)
        self.assertTrue(c.pause_mission()[0])
        c.step_sync(.1)
        self.assertEqual(c.state, "PAUSED")
        self.assertTrue(c.start_mission(False)[0])
        self.assertEqual(c.state, "RETURNING")
        for st in self.boats.values():
            st.last_rx_ts = 0
        c.step_sync(.1)
        self.assertEqual(c.state, "EMERGENCY_HOLD")

    def test_rotated_return_waits_for_ack(self):
        c = self.c
        c.geofence.set_from_polygon([(-2.5,0),(2.5,0),(2.5,25),(-2.5,25)], margin_m=.5)
        for st in self.boats.values():
            st.east_m, st.north_m = -st.north_m, st.east_m
        self.assertTrue(c.return_to_dock()[0])
        self.assertTrue(c.geofence.validate_points(list(c.dock_slots.values()))["valid"])
        for bid, pos in c.dock_slots.items():
            self.boats[bid].east_m, self.boats[bid].north_m = pos
        c.step_sync(.1)
        for bid, req in c._hold_requests.items():
            self.boats[bid].hold_ack = req["seq"]
        c.step_sync(.1)
        self.assertEqual(c.state, "RETURNING")
        for st in self.boats.values():
            st.fc_mode = st.mode = "HOLD"
        c.step_sync(.1)
        self.assertEqual(c.state, "IDLE")

    def test_dual_only(self):
        c = self.c
        c.mission.load_dual_preset("usv1", "usv3", "dual_line_astern")
        self.assertTrue(c.return_to_dock()[0])
        self.assertEqual(set(c.dock_slots), {"usv1", "usv3"})
        c.stop_mission()
        self.assertEqual(set(c.fleet.sent), {("usv1", "hold"), ("usv3", "hold")})

    def test_lost_hold_retry_timeout(self):
        c = self.c
        c.emergency_hold()
        req = c._hold_requests["usv0"]
        req["sent"] -= .5
        c.step_sync(.1)
        self.assertEqual(req["attempts"], 2)
        self.boats["usv0"].fc_mode = "HOLD"
        self.boats["usv0"].hold_ack = "wrong"
        req["since"] -= 4
        c.step_sync(.1)
        self.assertEqual(req["status"], "timeout")
        self.boats["usv0"].hold_ack = req["seq"]
        c.step_sync(.1)
        self.assertEqual(req["status"], "confirmed")

    def test_bad_udp_never_refreshes_position(self):
        link = self.c.fleet
        now = self.boats["usv0"].last_rx_ts
        addr = ("127.0.0.1", 15100)
        msg = dict(type="telem", boat_id="usv0", armed=True, mode="GUIDED", lat=22, lon=113)
        for override in (dict(speed_mps=float("nan")), dict(agent_port=-1), dict(armed="false")):
            link._receive(dict(msg, **override), addr)
        self.assertEqual(self.boats["usv0"].last_rx_ts, now)
        link._receive(msg, addr)
        self.assertFalse(self.c.get_preflight_check()["ready"])

    def test_recording_failure_blocks_start(self):
        self.c.recorder = MagicMock(is_recording=False)
        self.c.recorder.start.side_effect = OSError("disk full")
        self.assertFalse(self.c.start_mission()[0])
        self.assertEqual(self.c.state, "IDLE")


class ApiTests(OfflineCase):
    def setUp(self):
        super().setUp()
        c = self.c = fixture()
        self.rec = FormationRecorder(str(self.tmp))
        self.fence = self.tmp / "fence.json"
        app = create_app(str(self.tmp), c.cfg, c.fleet, c.mission, c.geofence, c, self.rec,
                         geofence_save_path=str(self.fence))
        self.api = app.test_client()

    def layout(self, **changes):
        info = self.api.get("/api/site/layout").get_json()
        data = dict(token=info["token"], center_e=18, center_n=-53, angle_deg=-30,
                    length_m=25, width_m=8, margin_m=.5, confirmed=True)
        return dict(data, **changes)

    def test_layout_preserves_all_four_paths_and_reloads(self):
        m = self.c.mission
        original = m.get_transformed_envelope_points()
        info = self.api.get("/api/site/layout").get_json()
        self.assertEqual(info["frame"]["count"], 8004)
        data = self.layout()
        r = self.api.post("/api/site/layout", json=data)
        self.assertEqual(r.status_code, 200, r.get_json().get("error"))
        self.assertEqual(r.get_json()["geofence"]["area_safe_m2"], 168)
        self.assertEqual(r.get_json()["geofence"]["area_raw_m2"], 200)
        new = m.get_transformed_envelope_points()
        self.assertEqual(len(new), len(original))
        a = math.radians(-30)
        for (x, y), (e, n) in zip(original, new):
            self.assertAlmostEqual(e, 18+(x-12.5)*math.cos(a)-y*math.sin(a), places=5)
            self.assertAlmostEqual(n, -53+(x-12.5)*math.sin(a)+y*math.cos(a), places=5)
        saved = GeofenceManager()
        saved.load_from_file(str(self.fence))
        restored = fixture().mission
        restored.update_transform(saved.alignment)
        self.assertEqual(new, restored.get_transformed_envelope_points())
        self.assertTrue(saved.validate_points(new)["valid"])
        self.assertFalse(self.c.fleet.sent)
        self.assertEqual(self.api.post("/api/site/layout", json=data).status_code, 409)

    def test_waterway_preview_for_bundled_tracks(self):
        m = self.c.mission
        for name, _, relative, _ in benchmark_runner.SCENARIOS[:4]:
            with self.subTest(scene=name):
                m.load_waypoints_csv_file(str(ROOT / relative), mode="auto")
                info = self.api.get("/api/site/layout").get_json()
                ref, frame = info["reference"], info["frame"]
                e, n = latlon_to_enu(ref["lat"], ref["lon"], m.origin_lat, m.origin_lon)
                plan = self.layout(center_e=e, center_n=n, angle_deg=ref["angle_deg"])
                result = self.api.post("/api/site/layout", json=plan)
                self.assertEqual(result.status_code, 200)
                val = result.get_json()["geofence_validation"]
                self.assertEqual(val["total_points"], frame["count"])
                expected = min(12 - frame["half_length"], 3.5 - frame["half_width"])
                self.assertAlmostEqual(expected, val["min_clearance_m"], delta=.001)
                self.assertTrue(val["valid"])
                self.assertEqual(m.transform.radius_scale, 1)
                self.assertEqual(m.transform.length_scale, 1)

    def test_failed_write_rolls_back_map_layout(self):
        plan = self.layout()
        old = self.c.mission.get_start_positions()
        with patch("core.geofence.os.replace", side_effect=OSError("disk full")):
            response = self.api.post("/api/site/layout", json=plan)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(old, self.c.mission.get_start_positions())
        self.assertFalse(self.fence.exists())
        self.assertFalse(self.c.fleet.sent)

    def test_resize_does_not_change_track_spacing(self):
        self.api.post("/api/site/layout", json=self.layout())
        points = self.c.mission.get_transformed_envelope_points()
        result = self.api.post("/api/site/layout", json=self.layout(length_m=31, width_m=10))
        self.assertTrue(result.get_json()["ok"])
        self.assertEqual(points, self.c.mission.get_transformed_envelope_points())

    def test_draft_does_not_change_live_site(self):
        old = self.c.geofence.to_dict()
        before = self.c.mission.get_start_positions()
        data = self.layout(confirmed=False)
        res = self.api.post("/api/site/draft", json=data)
        self.assertEqual(res.status_code, 200)
        info = self.api.get("/api/site/layout").get_json()
        self.assertEqual(info["token"], data["token"])
        draft = info["draft"]
        m = self.c.mission
        e, n = latlon_to_enu(draft["lat"], draft["lon"], m.origin_lat, m.origin_lon)
        self.assertAlmostEqual(e, 18)
        self.assertAlmostEqual(n, -53)
        self.assertEqual(self.api.post("/api/site/layout", json=data).status_code, 400)
        self.assertEqual(old, self.c.geofence.to_dict())
        self.assertEqual(before, self.c.mission.get_start_positions())
        self.assertFalse(self.fence.exists())
        self.assertFalse(self.c.fleet.sent)

    def test_bad_layout_preserves_saved_site(self):
        self.assertEqual(self.api.post("/api/site/layout", json=self.layout()).status_code, 200)
        old = self.fence.read_bytes()
        points = self.c.mission.get_transformed_envelope_points()
        for changes in (dict(width_m=3), dict(length_m=20), dict(angle_deg="nan"),
                        dict(margin_m=-.5), dict(margin_m=4), dict(center_e=1e8)):
            with self.subTest(changes=changes):
                r = self.api.post("/api/site/layout", json=self.layout(**changes))
                self.assertEqual(r.status_code, 400)
                self.assertEqual(old, self.fence.read_bytes())
                self.assertEqual(points, self.c.mission.get_transformed_envelope_points())

    def test_new_plan_invalidates_open_editor(self):
        data = self.layout()
        self.assertEqual(self.api.post("/api/geofence/config", json={"margin_m":.4}).status_code, 200)
        for path in ("layout", "draft"):
            self.assertEqual(self.api.post("/api/site/"+path, json=data).status_code, 409)
        self.assertEqual(self.c.geofence.margin_m, .4)

    def test_field_width_does_not_scale_formation(self):
        boat = self.c.fleet._states["usv0"]
        boat.lat, boat.lon = 22.1, 113.1
        old = self.c.mission.get_transformed_envelope_points()
        def mark(action):
            return self.api.post("/api/site/two_point", json=dict(action=action, width_m=8))
        self.assertEqual(mark("mark_a").status_code, 200)
        boat.lat, boat.lon = enu_to_latlon(25, 0, boat.lat, boat.lon)
        self.assertEqual(mark("mark_b").status_code, 200)
        self.assertEqual(old, self.c.mission.get_transformed_envelope_points())
        self.assertEqual(self.c.geofence.to_dict()["area_raw_m2"], 200)
        self.assertEqual(self.api.post("/api/site/align", json={"azimuth_deg":90, "width_m":8}).status_code, 200)
        self.assertEqual(self.c.mission.transform.radius_scale, 1)

    def test_edit_lock(self):
        self.assertTrue(self.c.start_mission(False)[0])
        for state in ("RUNNING", "STAGING", "STAGED", "PAUSED_BY_RC", "PAUSED", "RETURNING", "EMERGENCY_HOLD"):
            self.c.state = state
            for path in ("mission/transform", "geofence/clear", "origin", "site/align", "site/layout", "site/draft", "fleet/configure"):
                with self.subTest(state=state, path=path):
                    self.assertEqual(self.api.post("/api/"+path, json={}).status_code, 409)
        self.assertEqual(self.api.post("/api/mission/emergency_hold").status_code, 200)

    def test_invalid_transform_rolls_back(self):
        m = self.c.mission
        old = m.get_start_positions()
        for offset in (10, "NaN"):
            r = self.api.post("/api/mission/transform", json={"offset_n_m":offset})
            self.assertEqual(r.status_code, 400)
            self.assertEqual(old, m.get_start_positions())
            self.assertTrue(self.c.validate_plan()["valid"])

    def test_switch_retains_site(self):
        p = Path(benchmark_runner.SCENARIOS[2][2])
        (self.tmp / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, self.tmp / p)
        r = self.api.post("/api/site/align", json={"mode":"azimuth", "azimuth_deg":90})
        self.assertEqual(r.status_code, 200, r.get_json().get("error"))
        saved = self.fence.read_bytes()
        r = self.api.post("/api/mission/bundled", json={"which":"5x25_s2"})
        self.assertEqual(r.status_code, 200, r.get_json().get("error"))
        self.assertEqual(self.c.mission.transform.rotation_deg, 90)
        self.assertEqual(self.fence.read_bytes(), saved)
        gf = GeofenceManager()
        gf.load_from_file(str(self.fence))
        self.assertEqual(gf.alignment["rotation_deg"], 90)

    def test_two_point_does_not_commit_invalid_b(self):
        boat = self.c.fleet._states["usv0"]
        boat.lat, boat.lon = 22.1, 113.1
        original = self.c.mission.origin_lat, self.c.mission.origin_lon
        for action, status in (("mark_a", 200), ("mark_b", 400)):
            res = self.api.post("/api/site/two_point", json={"action":action, "boat_id":"usv0"})
            self.assertEqual(res.status_code, status)
            self.assertEqual(original, (self.c.mission.origin_lat, self.c.mission.origin_lon))
            self.assertFalse(self.fence.exists())

    def test_corrupt_site_is_not_replaced(self):
        self.fence.write_text("{")
        with self.assertRaises(ValueError):
            self.c.geofence.load_from_file(str(self.fence))
        self.assertEqual(self.fence.read_text(), "{")

    def test_connection_change_requires_new_telemetry(self):
        r = self.api.post("/api/fleet/configure", json={"boat_id":"usv1", "agent_port":99999})
        self.assertEqual(r.status_code, 400)
        self.assertTrue(self.c.fleet.get_state("usv1").connected)
        r = self.api.post("/api/fleet/configure", json={"boat_id":"usv1", "host":"192.0.2.1"})
        self.assertEqual(r.status_code, 200)
        self.assertFalse(self.c.fleet.get_state("usv1").connected)
        self.assertFalse(self.c.start_mission(False)[0])

    def test_no_remote_arming(self):
        self.assertEqual(self.api.post("/api/fleet/arm", json={"arm":True}).status_code, 403)
        self.assertEqual(self.api.post("/api/fleet/mode", json={"mode":"GUIDED"}).status_code, 403)
        self.assertFalse(self.c.fleet.sent)

    def test_unique_records_and_replay(self):
        states = self.c.fleet.get_states()
        states["usv3"].connected = False
        del states["usv1"]
        names = []
        for _ in range(2):
            names.append(self.rec.start({}, {}))
            self.rec.record_tick(.1, "RUNNING", states, {}, {})
            self.rec.stop()
        self.assertNotEqual(*names)
        r = self.api.get("/api/records/"+names[0]+"/replay")
        self.assertEqual(set(r.get_json()["frames"][0]["boats"]), {"usv0","usv2"})


class AgentTests(OfflineCase):
    def setUp(self):
        super().setUp()
        with patch.dict(sys.modules, {m: MagicMock() for m in (
                "rospy", "geometry_msgs.msg", "mavros_msgs.msg", "mavros_msgs.srv",
                "sensor_msgs.msg", "std_msgs.msg")}):
            from onboard.usv_mavros_agent import USVMavrosAgent
        with patch("socket.socket", new_callable=MagicMock), patch("threading.Thread"):
            a = self.a = USVMavrosAgent("usv1", "127.0.0.1", 15000, 15101)
        a.armed, a.mode, a.fc_connected, a.gps_fix = True, "GUIDED", True, 3
        a.fc_ts = a.rc_ts = a.gps_ts = a.fix_ts = a.heading_ts = time.monotonic()
        a.rc_ch5, a.rc_ch6, a.watchdog_s = 1951, 1051, 2
        a.sock, a._publish_setpoint = MagicMock(), MagicMock()
        self.addr = ("127.0.0.1", 15000)
        self.goto = dict(cmd="goto_global", boat_id="usv1", lat=22, lon=113,
                         speed_mps=.5, heading_deg=90, command_id="100")

    def test_hold_and_out_of_order_commands(self):
        a = self.a
        a._receive(dict(self.goto, boat_id="usv0"), self.addr)
        a._receive(dict(self.goto, lat=float("nan")), self.addr)
        self.assertIsNone(a.active_goto)
        a._receive(self.goto, self.addr)
        self.assertIsNotNone(a.active_goto)
        for _ in range(2):
            a._receive(dict(self.goto, cmd="hold", command_id="101"), self.addr)
        a._receive(self.goto, self.addr)
        self.assertEqual(a.hold_ack, "101")
        self.assertIsNone(a.active_goto)

    def test_ping_and_repeated_target_do_not_reset_watchdog(self):
        a = self.a
        a._receive(self.goto, self.addr)
        a.last_goto_ts -= 3
        a._receive(dict(self.goto, cmd="ping", ping_ts=1), self.addr)
        a._receive(self.goto, self.addr)
        with patch("threading.Thread") as worker:
            a._control_tick(time.monotonic())
            worker.assert_called_once()
        self.assertTrue(a.hold_pending)
        self.assertIsNone(a.active_goto)
        a._publish_setpoint.assert_not_called()

    def test_stale_rc_blocks_target(self):
        self.a.rc_ts -= 3
        self.a._receive(self.goto, self.addr)
        self.assertIsNone(self.a.active_goto)

    def test_zero_speed_goto_publishes_idle_anchor_instead_of_global_wp(self):
        a = self.a
        a._publish_setpoint = type(a)._publish_setpoint.__get__(a, type(a))
        a._last_anchor_ts = 0.0
        a.pub_raw_global = MagicMock()
        a.pub_raw_local = MagicMock()
        a._publish_setpoint(dict(self.goto, speed_mps=0.0), time.monotonic())
        a.pub_raw_global.publish.assert_not_called()
        a.pub_raw_local.publish.assert_called_once()

    def test_hold_pending_cancelled_when_ch5_leaves_guided_and_publishes_idle_in_guided(self):
        a = self.a
        now = time.monotonic()
        a.hold_pending = True
        a.active_goto = None
        a._last_anchor_ts = 0.0
        a.pub_raw_local = MagicMock()
        with patch("threading.Thread") as worker:
            a._control_tick(now)
            worker.assert_called_once()
        a.pub_raw_local.publish.assert_called_once()

        # Operator flicks CH5 to middle LOITER (1501) before 1Hz /mavros/state updates mode
        a.rc_ch5 = 1501
        a.rc_ts = now + 1.0
        a.pub_raw_local.reset_mock()
        with patch("threading.Thread") as worker:
            a._control_tick(now + 1.0)
            worker.assert_not_called()
        self.assertFalse(a.hold_pending)
        a.pub_raw_local.publish.assert_not_called()

    def test_do_change_speed_caches_only_on_ack_and_publishes_wp_first(self):
        a = self.a
        a._publish_setpoint = type(a)._publish_setpoint.__get__(a, type(a))
        call_order = []
        a.pub_raw_global = MagicMock(publish=MagicMock(side_effect=lambda *_: call_order.append("wp")))

        def fake_cmd(**kwargs):
            call_order.append("speed")
            return MagicMock(success=False, result=4)

        a.srv_cmd_long = fake_cmd
        with patch("threading.Thread", side_effect=lambda target, daemon=True: MagicMock(start=target, is_alive=lambda: False)):
            a._publish_setpoint(dict(self.goto, speed_mps=0.8), time.monotonic() + 1.0)
        self.assertEqual(call_order, ["wp", "speed"])
        self.assertEqual(a._last_sent_speed, -1.0)

        a.srv_cmd_long = lambda **kwargs: MagicMock(success=True, result=0)
        with patch("threading.Thread", side_effect=lambda target, daemon=True: MagicMock(start=target, is_alive=lambda: False)):
            a._publish_setpoint(dict(self.goto, speed_mps=0.8), time.monotonic() + 2.0)
        self.assertAlmostEqual(a._last_sent_speed, 0.8)

    def test_loiter_takeover_and_servo3_pwm_right(self):
        c = fixture()
        link = c.fleet
        msg = dict(
            type="telem", boat_id="usv0", armed=True, mode="LOITER",
            fc_connected=True, lat=22.37059, lon=113.53159, heading_deg=90.0,
            speed_mps=0.1, gps_fix=3, satellites=18, hdop=0.8, battery_v=12.1,
            rc_ch5=1501, rc_ch6=1051, rc_out=[1520, 0, 1480, 0],
            fc_age_s=0.2, gps_age_s=0.1, heading_age_s=0.1,
        )
        link._receive(msg, ("192.168.7.5", 15100))
        st = link.get_state("usv0")
        self.assertTrue(st.rc_takeover)
        self.assertEqual(st.pwm_left, 1520)
        self.assertEqual(st.pwm_right, 1480)


class ScenarioTests(OfflineCase):
    def test_five_scenarios(self):
        random.seed(1218)
        with patch.object(benchmark_runner, "_render_comparison_png"):
            report = benchmark_runner.run_batch_benchmark(str(ROOT), load_config(ROOT/"config.yaml"),
                                                          {}, {}, str(self.tmp), False)
        self.assertEqual(len(report["results"]), 5)
        for row in report["results"]:
            self.assertTrue(row["passed"], row)
