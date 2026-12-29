"""分船航线离线集成测试。使用模拟状态，拦截所有网络连接。"""
import math
from test_safety import OfflineCase, fixture, create_app, FormationRecorder
from core.route_planner import build_routes, closest_approach, sample_route


def line(a, b, speed=1):
    return {"points": [a,b], "speed_mps": speed}


class RouteTests(OfflineCase):
    def setUp(self):
        super().setUp()
        c = self.c = fixture()
        self.m = c.mission
        c.geofence.set_from_polygon([(-12,-6),(12,-6),(12,6),(-12,6)], margin_m=.5)
        self.m.update_transform(dict(rotation_deg=143.3, offset_e_m=-5, offset_n_m=-9,
                                     time_scale=2, length_scale=.7))
        self.api = create_app(str(self.tmp), c.cfg, c.fleet, self.m, c.geofence, c,
                              FormationRecorder(str(self.tmp))).test_client()
        self.routes = {f"usv{i}": line((-8,y), (8,y), .65) for i,y in enumerate((-3,-1,1,3))}
        self.boats = c.fleet._states
        for bid, route in self.routes.items():
            self.boats[bid].east_m, self.boats[bid].north_m = route["points"][0]

    def state(self):
        return self.api.get("/api/state").get_json()["data"]

    def post(self, routes, preview=False, token=None):
        return self.api.post("/api/routes/check" if preview else "/api/mission/routes",
                             json=dict(routes=routes, token=token or self.state()["plan_token"]))

    def test_four_routes_map_coordinates_and_start(self):
        before = self.state()
        token = before["plan_token"]
        checked = self.post(self.routes, True).get_json()["check"]
        self.assertTrue(checked["valid"], checked)
        self.assertAlmostEqual(checked["min_distance_m"], 2)
        self.assertEqual(self.state()["plan_token"], token)
        self.assertEqual(self.m.mission_mode, "formation")
        self.assertEqual(self.post(self.routes,token=token).status_code, 200)
        self.assertEqual(self.post(self.routes,token=token).status_code, 409)
        snapshot = self.state()
        self.assertEqual(snapshot["mission"]["mission_mode"], "routes")
        self.assertFalse(self.m.intruder_track)
        self.assertEqual(set(snapshot["participants"]),set(self.routes))
        for bid, route in self.routes.items():
            self.assertEqual(snapshot["start_slots"][bid],list(route["points"][0]))
            self.assertAlmostEqual(self.m.sample_boats(2)[bid]["x"], -6.7)
        self.assertAlmostEqual(self.m.duration_s, 16/.65)
        self.assertEqual(self.c.fleet.sent, [])
        self.assertTrue(self.c.stage_mission(True)[0])
        self.c.step_sync(.1)
        self.assertEqual(self.c.state,"RUNNING")
        self.assertEqual(self.post(self.routes).status_code, 409)
        self.c.step_sync(.1)
        self.assertEqual(sum(cmd=="goto_global" for _,cmd in self.c.fleet.sent), 4)
        self.boats["usv1"].north_m = -2.9
        self.c.step_sync(.1)
        self.assertEqual(self.c.state,"EMERGENCY_HOLD")

    def test_exact_crossing_and_staggered_crossing(self):
        routes = {"usv0":line((-3.05,0),(8,0)), "usv3":line((0,-3.05),(0,5))}
        token = self.state()["plan_token"]
        result = self.post(routes,True).get_json()["check"]
        self.assertAlmostEqual(result["time_s"],3.05)
        self.assertAlmostEqual(result["distance_m"],0)
        self.assertEqual(self.post(routes).status_code, 400)
        self.assertEqual(self.state()["plan_token"], token)
        self.assertEqual(self.m.mission_mode, "formation")
        routes["usv3"]["speed_mps"] = .3
        self.assertEqual(self.post(routes).status_code, 200)
        self.assertEqual(set(self.c.participants()),{"usv0","usv3"})

    def test_early_arrival_and_corner(self):
        a, b = build_routes({"usv0":line((0,0),(1,0)), "usv1":line((1,-5),(1,5))}).values()
        self.assertEqual(closest_approach(a,b), (0.,5.))
        self.assertEqual(sample_route(a,6)["speed"], 0)
        track = build_routes({"usv2":{"points":[[0,0],[2,0],[2,5]],"speed_mps":1}})["usv2"]
        self.assertEqual(sample_route(track,1)["vy"],0)
        self.assertEqual(sample_route(track,2)["vy"],1)
        self.assertEqual(sample_route(track,3)["x"],2)

    def test_stage_crossing_and_direct_start(self):
        self.assertEqual(self.post(self.routes).status_code,200)
        p, q = self.boats["usv0"], self.boats["usv1"]
        p.north_m, q.north_m = q.north_m, p.north_m
        self.assertFalse(self.c.stage_mission(True)[0])
        self.assertFalse(self.c.start_mission(False)[0])
        p.north_m, q.north_m = q.north_m, p.north_m
        p.east_m += 2
        self.assertFalse(self.c.start_mission(False)[0])
        self.assertTrue(self.c.stage_mission(True)[0])
        p.east_m -= 2
        with self.assertRaises(ValueError):
            self.c.update_params({"inter_usv_safe_dist_m":2.5})
        # 模拟集结时新增危险，自动启动前仍需复核。
        self.m.add_custom_buoy(0,-3)
        self.c.step_sync(.1)
        self.assertNotEqual(self.c.state, "RUNNING")

    def test_pause_drift_requires_new_stage(self):
        self.assertEqual(self.post(self.routes).status_code,200)
        self.assertTrue(self.state()["geofence_validation"]["stage"]["at_start"])
        self.assertTrue(self.c.start_mission(False)[0])
        self.assertTrue(self.c.pause_mission()[0])
        self.boats["usv0"].east_m += 3
        self.assertFalse(self.c.start_mission(False)[0])

    def test_buoy_mid_segment_and_fence_recheck(self):
        self.assertEqual(self.post(self.routes).status_code,200)
        self.assertTrue(self.c.validate_plan()["valid"])
        self.m.add_custom_buoy(0,-3)
        self.assertFalse(self.c.validate_plan()["valid"])
        self.assertFalse(self.c.start_mission(False)[0])
        self.assertFalse(self.c.stage_mission()[0])
        self.m.clear_custom_buoys()
        self.assertTrue(self.c.validate_plan()["valid"])
        self.c.geofence.set_enabled(False)
        self.assertFalse(self.c.validate_plan()["valid"])

    def test_invalid_inputs_and_old_single_endpoint(self):
        for route in [line((0,0),(0,0)), line((0,0),(12,5)), line((1,2),(math.nan,2)),
                      line((0,0),(1,1),2), {"points":[[1,2]]}]:
            self.assertEqual(self.post({"usv1":route}).status_code,400)
        for routes in [{},{"usv9":line((0,0),(1,1))}]:
            self.assertEqual(self.post(routes).status_code,400)
        res = self.api.post("/api/mission/single",json=dict(boat_id="usv2",preset="custom_waypoints",
                            params={"waypoints":[[1,2],[5,2]]}))
        self.assertEqual(res.status_code,200)
        self.assertEqual(self.state()["start_slots"],{"usv2":[1.,2.]})
        self.assertEqual(self.api.post("/api/mission/transform",json={"offset_e_m":4}).status_code,400)
        self.assertEqual(self.state()["start_slots"],{"usv2":[1.,2.]})
