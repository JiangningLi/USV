"""Flask Web 上位机地面站后端服务（REST API + 离线地图瓦片代理 + 历史回放 + 批量评测 + 4面板绘图）。"""
import copy
import csv
from functools import wraps
import json
import math
import os
import threading
import uuid
import tempfile
from ipaddress import IPv4Address
from typing import Any, Dict

import yaml
from flask import Flask, Response, jsonify, request, send_from_directory

from core.fleet_link import BaseFleetLink
from core.geo import latlon_to_enu, rotate_2d, enu_to_latlon
from core.formation_controller import FormationController
from core.geofence import GeofenceManager, save_json_atomic
from core.mission_loader import MissionManager
from core.qgc_bridge import QgcBridge
from core.route_planner import build_routes
from core.recorder import FormationRecorder
from core.v6_online import SCENARIOS
from core.tile_cache import TileCacheManager


def create_app(
    base_dir: str,
    cfg: Dict[str, Any],
    fleet: BaseFleetLink,
    mission: MissionManager,
    geofence: GeofenceManager,
    controller: FormationController,
    recorder: FormationRecorder,
    config_path: str = "",
    geofence_save_path: str = "",
) -> Flask:
    static_dir = os.path.join(base_dir, "gcs", "static")
    uploads_dir = os.path.join(base_dir, cfg.get("data", {}).get("uploads_dir", "uploads"))
    tile_cache_dir = os.path.join(base_dir, cfg.get("data", {}).get("tile_cache_dir", "tile_cache"))
    data_dir = os.path.join(base_dir, "data")
    if not geofence_save_path:
        geofence_save_path = os.path.join(data_dir, "saved_geofence.json")
    os.makedirs(uploads_dir, exist_ok=True)
    os.makedirs(tile_cache_dir, exist_ok=True)

    def _persist_gf():
        if cfg.get("lock_experiment_geofence"):
            raise ValueError("实验围栏已锁定，请在实验配置中核对坐标与边界")
        geofence.save_to_file(geofence_save_path, mission.origin_lat, mission.origin_lon, mission.transform.to_dict())

    tiles = TileCacheManager(tile_cache_dir)
    qgc_bridge = QgcBridge()
    bench_lock = threading.Lock()
    bench_state: Dict[str, Any] = {"running": False, "last_report": None, "error": ""}

    app = Flask(__name__, static_folder=static_dir, static_url_path="/static")
    app.extensions["qgc_bridge"] = qgc_bridge
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

    def _err(msg: str, code: int = 400):
        return jsonify({"ok": False, "error": str(msg)}), code

    plan_token = uuid.uuid4().hex

    def planning_only(view):
        """编辑和状态切换串行提交。失败时恢复原计划，防止部分更新。"""
        @wraps(view)
        def guarded(*args, **kwargs):
            nonlocal plan_token
            # 不在控制锁内等待上传。
            if request.mimetype == "multipart/form-data":
                request.files
            else:
                request.get_data()
            with controller._lock:
                if controller.state not in ("IDLE", "COMPLETED"):
                    return _err("任务已锁定，请先停止再修改计划", 409)
                old = copy.deepcopy(vars(mission), {id(mission._lock): mission._lock})
                fence = copy.deepcopy(vars(geofence))
                mark = dict(two_point_a)
                try:
                    response = app.make_response(view(*args, **kwargs))
                    if response.status_code < 400:
                        plan_token = uuid.uuid4().hex
                        controller.metrics["staging_ready"] = False
                        return response
                except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
                    response = _err(str(exc))
                except Exception:
                    app.logger.exception("更新计划失败")
                    response = _err("未保存更改", 500)
                vars(mission).update(old)
                vars(geofence).update(fence)
                two_point_a.clear()
                two_point_a.update(mark)
                if (fleet.origin_lat, fleet.origin_lon) != (mission.origin_lat, mission.origin_lon):
                    fleet.set_origin(mission.origin_lat, mission.origin_lon)
                    cfg["origin"].update(lat=mission.origin_lat, lon=mission.origin_lon)
                controller._validation_key = None
                return response
        return guarded

    @app.route("/")
    def index():
        return send_from_directory(static_dir, "index.html")

    # ------------------------------------------------------------------
    # 全局状态 & 起航前自动体检
    # ------------------------------------------------------------------
    @app.route("/api/state", methods=["GET"])
    def api_state():
        with controller._lock:
            snap = controller.get_snapshot()
            snap["plan_token"] = plan_token
            snap["two_point_a"] = dict(two_point_a)
        snap["qgc"] = qgc_bridge.status()
        return jsonify({"ok": True, "data": snap})

    @app.route("/api/qgc/select", methods=["POST"])
    def api_qgc_select():
        if not qgc_bridge.status()["available"]:
            return _err("QGC 转发未启动，请检查运行模式及端口", 409)
        body = request.get_json(silent=True) or {}
        st = qgc_bridge.set_active_boat(str(body.get("boat_id", "none")))
        msg = "已关闭 QGC 转发" if st["active_boat"] == "none" else f"QGC 已切换连接 -> {st['active_boat']} (127.0.0.1:14550)"
        return jsonify({"ok": True, "qgc": st, "message": msg})

    @app.route("/api/preflight", methods=["GET"])
    def api_preflight():
        return jsonify({"ok": True, "data": controller.get_preflight_check()})

    @app.route("/api/origin", methods=["POST"])
    def api_set_origin():
        body = request.get_json(silent=True) or {}
        if "boat_id" in body:
            st = fleet.get_state(str(body["boat_id"]))
            if controller.navigation_issue(st) or abs(st.lat) < 0.1:
                return _err("所选船只未在线或无有效 GPS 经纬度")
            lat, lon = st.lat, st.lon
        else:
            try:
                lat = float(body["lat"])
                lon = float(body["lon"])
            except Exception:
                return _err("请提供有效的 lat 和 lon")
        if not (-90 < lat < 90 and -180 <= lon <= 180):
            return _err("经纬度超出范围")
        if geofence.enabled and fleet.run_mode() == "real":
            return _err("已有现场围栏，请使用两点标定同步更新原点与围栏")
        mission.set_origin(lat, lon)
        fleet.set_origin(lat, lon)
        controller.clear_trails()
        _persist_gf()
        return jsonify({"ok": True, "origin": {"lat": lat, "lon": lon}, "message": f"ENU 原点已设为 ({lat:.6f}, {lon:.6f})"})

    # ------------------------------------------------------------------
    # 任务执行控制 & 动态变队形
    # ------------------------------------------------------------------
    @app.route("/api/mission/stage", methods=["POST"])
    def api_stage():
        body = request.get_json(silent=True) or {}
        ok, msg = controller.stage_mission(auto_start=bool(body.get("auto_start", False)))
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/mission/start", methods=["POST"])
    def api_start():
        body = request.get_json(silent=True) or {}
        ok, msg = controller.start_mission(auto_record=bool(body.get("auto_record", True)))
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/mission/pause", methods=["POST"])
    def api_pause():
        ok, msg = controller.pause_mission()
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)

    @app.route("/api/mission/stop", methods=["POST"])
    def api_stop():
        ok, msg = controller.stop_mission()
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/mission/emergency_hold", methods=["POST"])
    def api_emergency_hold():
        body = request.get_json(silent=True) or {}
        ok, msg = controller.emergency_hold(reason=str(body.get("reason", "上位机一键急停")))
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/mission/return_to_dock", methods=["POST"])
    def api_return_to_dock():
        body = request.get_json(silent=True) or {}
        ok, msg = controller.return_to_dock(
            dock_e=float(body.get("dock_e", 0.0)),
            dock_n=float(body.get("dock_n", 0.0)),
            spacing_m=float(body.get("spacing_m", 3.2)),
        )
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/mission/reconfigure", methods=["POST"])
    def api_reconfigure():
        body = request.get_json(silent=True) or {}
        if not fleet.is_sim():
            return _err("动态变队尚未通过实船轨迹校验，仅仿真可用", 409)
        ok, morph, msg = controller.reconfigure_formation(
            shape=str(body.get("shape", "nominal")),
            radius_scale=float(body.get("radius_scale", 1.0)),
            transition_s=float(body.get("transition_s", 4.0)),
        )
        return jsonify({"ok": ok, "morph": morph, "message": msg}), (200 if ok else 400)

    @app.route("/api/trails/clear", methods=["POST"])
    def api_clear_trails():
        controller.clear_trails()
        return jsonify({"ok": True})

    # ------------------------------------------------------------------
    # 控制参数热调 & 仿真扰动压测
    # ------------------------------------------------------------------
    @app.route("/api/controller/params", methods=["POST"])
    def api_controller_params():
        body = request.get_json(silent=True) or {}
        try:
            params = controller.update_params(body)
        except (ValueError, TypeError, OverflowError) as exc:
            return _err(str(exc))
        return jsonify({"ok": True, "params": params, "message": "控制与容错参数已实时生效"})

    @app.route("/api/sim/disturbances", methods=["POST"])
    def api_sim_disturbances():
        body = request.get_json(silent=True) or {}
        ok, dist, msg = fleet.set_disturbances(body)
        return jsonify({"ok": ok, "disturbances": dist, "message": msg}), (200 if ok else 400)

    @app.route("/api/hydro/env", methods=["POST"])
    def api_hydro_env():
        body = request.get_json(silent=True) or {}
        ok, env, msg = fleet.set_hydro_env(body)
        return jsonify({"ok": ok, "hydro_env": env, "message": msg}), (200 if ok else 400)

    @app.route("/api/sim/battery", methods=["POST"])
    def api_sim_battery():
        body = request.get_json(silent=True) or {}
        ok, msg = fleet.sim_set_battery(str(body.get("boat_id", "usv1")), float(body.get("voltage", 24.4)))
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    # ------------------------------------------------------------------
    # 交互式虚拟浮标（新增/拖拽移动/删除/清空）
    # ------------------------------------------------------------------
    @app.route("/api/buoys/add", methods=["POST"])
    def api_buoy_add():
        body = request.get_json(silent=True) or {}
        b = mission.add_custom_buoy(
            x=float(body.get("x", 15.0)),
            y=float(body.get("y", 0.0)),
            radius_m=float(body.get("radius_m", 0.8)),
            safety_buffer_m=float(body.get("safety_buffer_m", 0.6)),
            name=str(body.get("name", "")),
        )
        return jsonify({"ok": True, "buoy": b, "buoys": mission.buoys, "message": f"已添加虚拟浮标 {b['name']}"})

    @app.route("/api/buoys/move", methods=["POST"])
    def api_buoy_move():
        body = request.get_json(silent=True) or {}
        b = mission.move_custom_buoy(
            buoy_id=str(body.get("id", "")),
            x=float(body.get("x", 0.0)),
            y=float(body.get("y", 0.0)),
            radius_m=body.get("radius_m", None),
            safety_buffer_m=body.get("safety_buffer_m", None),
        )
        if not b:
            return _err("找不到指定浮标")
        return jsonify({"ok": True, "buoy": b, "buoys": mission.buoys})

    @app.route("/api/buoys/delete", methods=["POST"])
    def api_buoy_delete():
        body = request.get_json(silent=True) or {}
        ok = mission.delete_custom_buoy(str(body.get("id", "")))
        return jsonify({"ok": ok, "buoys": mission.buoys, "message": "已删除浮标" if ok else "YAML内置浮标请在对抗模式中开关"})

    @app.route("/api/buoys/clear", methods=["POST"])
    def api_buoy_clear():
        mission.clear_custom_buoys()
        return jsonify({"ok": True, "buoys": mission.buoys, "message": "已清空自定义虚拟浮标"})

    # ------------------------------------------------------------------
    # 预设编队、单船轨迹、内置样例与文件上传
    # ------------------------------------------------------------------
    @app.route("/api/mission/preset", methods=["POST"])
    def api_mission_preset():
        body = request.get_json(silent=True) or {}
        preset = str(body.get("preset", "helical_3plus1"))
        try:
            summary = mission.load_formation_preset(preset, body.get("params") or {})
            if preset in SCENARIOS and fleet.is_sim():
                fleet.sim_teleport(mission.simulation_poses())
                controller.clear_trails()
            return jsonify({"ok": True, "mission": summary})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/dual", methods=["POST"])
    def api_mission_dual():
        body = request.get_json(silent=True) or {}
        boat_a = str(body.get("boat_a", "usv1"))
        boat_b = str(body.get("boat_b", "usv3"))
        preset = str(body.get("preset", "dual_line_astern"))
        try:
            mission.clear_obstacles()
            summary = mission.load_dual_preset(boat_a, boat_b, preset, body.get("params") or {})
            if fleet.run_mode() in ("sim", "hitl") and controller.state in ("IDLE", "COMPLETED", "EMERGENCY_HOLD"):
                starts = mission.get_start_positions()
                tp = {bid: (r["x"], r["y"], r["yaw"]) for bid, r in starts.items()}
                fleet.sim_teleport(tp)
                controller.clear_trails()
            return jsonify({"ok": True, "mission": summary})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/select_boats", methods=["POST"])
    def api_mission_select_boats():
        body = request.get_json(silent=True) or {}
        boats = body.get("boats") or []
        try:
            summary = mission.apply_boat_selection(boats)
            if fleet.run_mode() in ("sim", "hitl") and controller.state in ("IDLE", "COMPLETED", "EMERGENCY_HOLD"):
                starts = mission.get_start_positions()
                tp = {bid: (r["x"], r["y"], r["yaw"]) for bid, r in starts.items()}
                if mission.intruder_track:
                    p0 = mission.intruder_track[0]
                    tp["usv3"] = (p0["x"], p0["y"], p0["yaw"])
                fleet.sim_teleport(tp)
                controller.clear_trails()
            return jsonify({"ok": True, "mission": summary, "message": f"参与船只已更新为: {', '.join(summary['active_boats'])}"})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/bundled", methods=["POST"])
    def api_mission_bundled():
        body = request.get_json(silent=True) or {}
        which = str(body.get("which", "5x25_s1"))
        bundled_5x25 = {
            "5x25_s1": os.path.join("field_trial_5x25m", "csv", "S1_head_on", "combined_3plus1_avoided_50hz.csv"),
            "5x25_s2": os.path.join("field_trial_5x25m", "csv", "S2_starboard_oblique", "combined_3plus1_avoided_50hz.csv"),
            "5x25_s3": os.path.join("field_trial_5x25m", "csv", "S3_head_on_weave", "combined_3plus1_avoided_50hz.csv"),
            "5x25_nom": os.path.join("field_trial_5x25m", "csv", "formation_only_no_intruder", "formation_3usv_50hz.csv"),
        }
        is_5x25 = which in bundled_5x25
        if is_5x25:
            csv_path = os.path.join(data_dir, bundled_5x25[which])
        elif which == "60s":
            csv_path = os.path.join(data_dir, "lake_trial_helical_3plus1_60s_20hz.csv")
        elif which == "20hz":
            csv_path = os.path.join(data_dir, "helical_3plus1_waypoints_20hz.csv")
        else:
            csv_path = os.path.join(data_dir, "helical_3plus1_waypoints_5hz.csv")

        try:
            if is_5x25:
                mission.clear_obstacles()
                if not geofence.raw_polygon and fleet.run_mode() != "real":
                    geofence.set_from_polygon(
                        [(0.0, -2.5), (25.0, -2.5), (25.0, 2.5), (0.0, 2.5)],
                        margin_m=0.5, source="yaml:lake_trial_5x25m")
            else:
                yaml_path = os.path.join(data_dir, "obstacles_3plus1_lake_trial.yaml")
                if os.path.isfile(yaml_path):
                    mission.load_obstacles_yaml_file(yaml_path)
            summary = mission.load_waypoints_csv_file(csv_path, mode="auto")
            # 仿真/HITL 切换场景时自动复位船只至新任务 t=0 起航位并清尾迹
            if fleet.run_mode() in ("sim", "hitl") and controller.state in ("IDLE", "COMPLETED", "EMERGENCY_HOLD"):
                starts = mission.get_start_positions()
                tp = {bid: (r["x"], r["y"], r["yaw"]) for bid, r in starts.items()}
                if mission.intruder_track:
                    p0 = mission.intruder_track[0]
                    tp["usv3"] = (p0["x"], p0["y"], p0["yaw"])
                fleet.sim_teleport(tp)
                controller.clear_trails()
            return jsonify({"ok": True, "mission": summary, "geofence": geofence.to_dict()})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/preset_5x25m", methods=["POST"])
    def api_gf_preset_5x25m():
        body = request.get_json(silent=True) or {}
        width_m = max(3.0, float(body.get("width_m", 5.0)))
        length_m = max(8.0, float(body.get("length_m", 25.0)))
        margin_m = max(0.0, float(body.get("margin_m", 0.5)))
        az_deg = float(mission.transform.rotation_deg)
        off_e = float(mission.transform.offset_e_m)
        off_n = float(mission.transform.offset_n_m)
        rad = math.radians(az_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        hw = width_m / 2.0
        rot_corners = [
            (round(x * ca - y * sa + off_e, 3), round(x * sa + y * ca + off_n, 3))
            for x, y in ((0.0, -hw), (length_m, -hw), (length_m, hw), (0.0, hw))
        ]
        gf = geofence.set_from_polygon(
            rot_corners,
            margin_m=margin_m,
            source=f"preset:{width_m:.0f}x{length_m:.0f}m",
        )
        _persist_gf()
        return jsonify({"ok": True, "geofence": gf, "message": f"已生成 {width_m:.0f}×{length_m:.0f}m 电子围栏（边距 {margin_m}m）"})

    # 通过经纬度在不同运行模式间传递草稿，始终与实际标定分开。
    draft_path = os.path.join(data_dir, "site_draft.json")

    def layout_frame():
        """将完整轨迹反转回任务坐标系，求矩形围栏所需的半长和半宽。"""
        tf = mission.transform
        angle = math.radians(tf.rotation_deg)
        pts = mission.get_transformed_envelope_points()
        if not pts:
            raise ValueError("请先加载航迹")
        xs, ys = zip(*(rotate_2d(x - tf.offset_e_m, y - tf.offset_n_m, -angle) for x, y in pts))
        if mission.mission_name.startswith("5x25m_"):
            ax, ay = 12.5 * tf.length_scale, 0.0
        else:
            ax, ay = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        dx, dy = rotate_2d(ax, ay, angle)
        return dict(anchor=[ax, ay], center=[tf.offset_e_m + dx, tf.offset_n_m + dy],
                    half_length=max(max(xs) - ax, ax - min(xs)),
                    half_width=max(max(ys) - ay, ay - min(ys)), count=len(xs))

    @app.get("/api/site/layout")
    def get_layout():
        with controller._lock:
            if controller.state not in ("IDLE", "COMPLETED") or geofence.teaching:
                return _err("请先结束任务或围栏示教", 409)
            try:
                frame = layout_frame()
            except ValueError as exc:
                return _err(str(exc))
            draft = None
            if os.path.isfile(draft_path):
                try:
                    with open(draft_path, encoding="utf-8") as f:
                        draft = json.load(f)
                except (OSError, ValueError):
                    app.logger.warning("无法读取场地草稿")
            return jsonify(ok=True, token=plan_token, frame=frame, draft=draft,
                           reference=cfg.get("gcs", {}).get("site_reference"))

    @app.post("/api/site/layout")
    def apply_layout():
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict) or body.get("token") != plan_token or geofence.teaching:
            return _err("计划已变化，请重新打开围栏编辑器", 409)
        if fleet.run_mode() == "real" and body.get("confirmed") is not True:
            return _err("请先现场核对水域和定位，再确认应用实船围栏")
        layout = parse_layout(body)
        e, n = layout["center_e"], layout["center_n"]
        deg = layout["angle_deg"]
        ax, ay = layout_frame()["anchor"]
        dx, dy = rotate_2d(ax, ay, math.radians(deg))
        geofence.set_from_rectangle(e, n, layout["length_m"], layout["width_m"], deg, layout["margin_m"])
        geofence.source = "map_layout"
        summary = mission.update_transform(dict(rotation_deg=deg, offset_e_m=e-dx, offset_n_m=n-dy))
        validation = controller.validate_plan(fresh=True)
        if not validation["valid"]:
            return _err("航迹缺失或超出内圈，已保留原场地")
        positions = {b: (p["x"], p["y"], p["yaw"]) for b, p in controller._start_slots().items()}
        _persist_gf()
        two_point_a.clear()
        if fleet.is_sim():
            fleet.sim_teleport(positions)
        controller.clear_trails()
        return jsonify(ok=True, geofence=geofence.to_dict(), mission=summary,
                       geofence_validation=validation, message="已保存围栏和航迹位置")

    def parse_layout(body):
        fields = ("center_e", "center_n", "length_m", "width_m", "angle_deg", "margin_m")
        layout = {k: float(body[k]) for k in fields}
        length, width, margin = layout["length_m"], layout["width_m"], layout["margin_m"]
        if (not all(math.isfinite(x) for x in layout.values())
                or not (3 <= length <= 1000 and 3 <= width <= 1000 and length * width >= 10)
                or not 0 <= margin < min(length, width) / 2
                or not -180 <= layout["angle_deg"] <= 180
                or max(abs(layout["center_e"]), abs(layout["center_n"])) > 10000):
            raise ValueError("请核对中心位置、长宽、角度与内缩边距")
        return layout

    @app.post("/api/site/draft")
    def save_layout_draft():
        body = request.get_json(silent=True)
        with controller._lock:
            if (controller.state not in ("IDLE", "COMPLETED") or geofence.teaching
                    or not isinstance(body, dict) or body.get("token") != plan_token):
                return _err("计划已变化，请重新打开围栏编辑器", 409)
            try:
                draft = parse_layout(body)
                draft["lat"], draft["lon"] = enu_to_latlon(
                    draft.pop("center_e"), draft.pop("center_n"), mission.origin_lat, mission.origin_lon)
                save_json_atomic(draft_path, draft)
            except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
                return _err(str(exc))
            return jsonify(ok=True, draft=draft, message="已保存本机草稿，当前围栏未改变")

    # 两点岸边快速定场地缓存点 A
    two_point_a: Dict[str, Any] = {}

    @app.route("/api/site/two_point", methods=["POST"])
    def api_site_two_point():
        """
        室外两点快速标定 5m x 25m 场地：
          1) action="mark_a": 船停在水域起点，设为原点 A (0, 0)
          2) action="mark_b": 船开到水域终点方向约 25m 处，自动算精确航向角 A->B，同步放置 5x25m 围栏与全部编队轨迹
        """
        body = request.get_json(silent=True) or {}
        action = str(body.get("action", "mark_a"))
        boat_id = str(body.get("boat_id", "usv0"))
        width_m = max(3.0, float(body.get("width_m", 5.0)))
        margin_m = max(0.0, float(body.get("margin_m", 0.5)))

        st = fleet.get_states().get(boat_id)
        if controller.navigation_issue(st) or (fleet.run_mode() == "real" and st.source_mode != "real"):
            return _err(f"{boat_id} 请核对飞控、定位和航向后重新标定")

        if action == "mark_a":
            if (not fleet.is_sim()) and fleet.run_mode() == "real":
                if abs(st.lat) < 0.1 and abs(st.lon) < 0.1:
                    return _err(f"{boat_id} 尚未获取有效 GPS 经纬度，请移至室外开阔处")
                # A 点只作为候选，B 点有效后一起提交。
                two_point_a.clear()
                two_point_a.update({"e": 0.0, "n": 0.0, "lat": st.lat, "lon": st.lon, "boat_id": boat_id})
            else:
                two_point_a.clear()
                two_point_a.update({"e": float(st.east_m), "n": float(st.north_m), "boat_id": boat_id})
            return jsonify({"ok": True, "point_a": dict(two_point_a), "message": f"已标定起点 A ({boat_id})，请开船沿安全水道前进约 25m 后点「标终点 B」"})

        if action == "mark_b":
            if "e" not in two_point_a:
                return _err("请先点击「标起点 A」记录水域起点")
            ae, an = float(two_point_a["e"]), float(two_point_a["n"])
            if two_point_a["boat_id"] != boat_id:
                return _err("请使用同一条船标定 A、B")
            be, bn = float(st.east_m), float(st.north_m)
            if "lat" in two_point_a:
                be, bn = latlon_to_enu(st.lat, st.lon, two_point_a["lat"], two_point_a["lon"])
            dist = math.hypot(be - ae, bn - an)
            if dist < 5.0:
                return _err(f"终点 B 距起点 A 仅 {dist:.1f} m（需至少 5 m 才能精确确定水道方向）")
            az_deg = math.degrees(math.atan2(bn - an, be - ae))
            # 只调整围栏，不拉伸任务或将实测水道向外延长。
            length_m = min(25.0, dist)
            rad = math.radians(az_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            hw = width_m / 2.0
            rot_corners = [
                (round(x * ca - y * sa + ae, 3), round(x * sa + y * ca + an, 3))
                for x, y in ((0.0, -hw), (length_m, -hw), (length_m, hw), (0.0, hw))
            ]
            gf = geofence.set_from_polygon(rot_corners, margin_m=margin_m, source=f"two_point:{boat_id}@{az_deg:.1f}deg")
            tf_up: Dict[str, Any] = {
                "rotation_deg": round(az_deg, 2),
                "offset_e_m": round(ae, 3),
                "offset_n_m": round(an, 3),
            }
            if "lat" in two_point_a:
                lat, lon = two_point_a["lat"], two_point_a["lon"]
                mission.set_origin(lat, lon)
                fleet.set_origin(lat, lon)
                cfg["origin"].update(lat=lat, lon=lon)
            summary = mission.update_transform(tf_up)
            val = controller.validate_plan()
            if not val["valid"]:
                return _err("两点标定后轨迹越界，已保留原场地")
            _persist_gf()
            two_point_a.clear()
            controller.clear_trails()
            return jsonify(
                {
                    "ok": True,
                    "azimuth_deg": round(az_deg, 2),
                    "measured_length_m": round(dist, 2),
                    "applied_length_m": length_m,
                    "geofence": gf,
                    "mission": summary,
                    "geofence_validation": val,
                    "message": f"两点定场地完成：实测 {dist:.1f}m / 方位 {az_deg:.1f}°，已生成 {width_m:.0f}×{length_m:.0f}m 围栏并同步对齐轨迹！",
                }
            )
        return _err(f"不支持的操作: {action}")

    @app.route("/api/site/align", methods=["POST"])
    def api_site_align():
        """
        实地 5m x 25m 场地一键坐标与航向对齐：
          - mode="boat_pose": 以指定船(默认 usv0)当前 GPS 为 ENU 原点 (0,0)，以船头朝向为 25m 长边主轴
          - mode="azimuth": 按给定方位角 azimuth_deg (0°=正东, 90°=正北) 同步旋转 5x25m 围栏与全部编队轨迹
        """
        body = request.get_json(silent=True) or {}
        mode = str(body.get("mode", "azimuth"))
        boat_id = str(body.get("boat_id", "usv0"))
        off_e = float(body.get("offset_e_m", 0.0))
        off_n = float(body.get("offset_n_m", 0.0))
        length_m = max(8.0, float(body.get("length_m", 25.0)))
        width_m = max(3.0, float(body.get("width_m", 5.0)))
        margin_m = max(0.0, float(body.get("margin_m", 0.5)))

        if mode == "boat_pose":
            st = fleet.get_states().get(boat_id)
            if controller.navigation_issue(st) or (fleet.run_mode() == "real" and st.source_mode != "real"):
                return _err("请核对飞控、定位和航向后再按船姿标定")
            # 实船有 GPS 时顺带更新全局 ENU 原点
            if abs(st.lat) > 0.1 and abs(st.lon) > 0.1 and not fleet.is_sim():
                mission.set_origin(st.lat, st.lon)
                fleet.set_origin(st.lat, st.lon)
                cfg["origin"]["lat"] = st.lat
                cfg["origin"]["lon"] = st.lon
            az_deg = round(math.degrees(st.yaw_rad), 1)
            off_e, off_n = (0.0, 0.0) if not fleet.is_sim() else (round(st.east_m, 2), round(st.north_m, 2))
            src_lbl = f"site_align:{boat_id}@{az_deg}deg"
        else:
            az_deg = float(body.get("azimuth_deg", 0.0))
            src_lbl = f"site_align:{az_deg:.1f}deg"

        rad = math.radians(az_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        hw = width_m / 2.0
        base_corners = [(0.0, -hw), (length_m, -hw), (length_m, hw), (0.0, hw)]
        rot_corners = [
            (round(x * ca - y * sa + off_e, 3), round(x * sa + y * ca + off_n, 3))
            for x, y in base_corners
        ]
        gf = geofence.set_from_polygon(rot_corners, margin_m=margin_m, source=src_lbl)
        summary = mission.update_transform(
            {
                "rotation_deg": round(az_deg, 2),
                "offset_e_m": round(off_e, 3),
                "offset_n_m": round(off_n, 3),
            }
        )
        val = controller.validate_plan()
        if not val["valid"]:
            return _err("对齐后轨迹越界，已保留原场地")
        _persist_gf()
        if fleet.run_mode() in ("sim", "hitl") and controller.state in ("IDLE", "COMPLETED", "EMERGENCY_HOLD"):
            starts = mission.get_start_positions()
            tp = {bid: (r["x"], r["y"], r["yaw"]) for bid, r in starts.items()}
            if mission.intruder_track:
                p0 = mission.intruder_track[0]
                tp["usv3"] = (p0["x"], p0["y"], p0["yaw"])
            fleet.sim_teleport(tp)
            controller.clear_trails()
        return jsonify(
            {
                "ok": True,
                "azimuth_deg": round(az_deg, 2),
                "origin": {"lat": mission.origin_lat, "lon": mission.origin_lon},
                "geofence": gf,
                "mission": summary,
                "geofence_validation": val,
                "message": f"已将 {length_m:g} × {width_m:g} m 围栏与航迹对齐至 {az_deg:.1f}°",
            }
        )

    @app.post("/api/routes/check", endpoint="api_check_routes")
    @app.post("/api/mission/routes")
    def api_routes():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _err("请提交分船航线")
        try:
            tracks = build_routes(body.get("routes"))
        except (ValueError, TypeError, OverflowError) as exc:
            return _err(str(exc))
        with controller._lock:
            if controller.state not in ("IDLE", "COMPLETED") or geofence.teaching:
                return _err("请停止任务并结束围栏示教", 409)
            if body.get("token") != plan_token:
                return _err("场地或计划已变动，请重新打开分船航线", 409)
            result = controller.route_check(tracks)
            if request.path == "/api/routes/check":
                return jsonify(ok=True, check=result)
            if not result["valid"]:
                return jsonify(ok=False, error=result["message"], check=result), 400
            summary = mission.load_routes(tracks)
            return jsonify(ok=True, mission=summary, check=result, message="分船航线已应用 · 尚未启动")

    @app.route("/api/mission/single", methods=["POST"])
    def api_mission_single():
        body = request.get_json(silent=True) or {}
        boat_id = str(body.get("boat_id", "usv0"))
        preset = str(body.get("preset", "rectangle"))
        try:
            summary = mission.load_single_preset(boat_id, preset, body.get("params") or {})
            if preset == "custom_waypoints":
                result = controller.route_check(mission.boat_tracks)
                if not result["valid"]:
                    return _err(result["message"])
            return jsonify({"ok": True, "mission": summary})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/upload_csv", methods=["POST"])
    def api_upload_csv():
        mode = str(request.form.get("mode", "auto"))
        target_boat = str(request.form.get("target_boat", "usv0"))
        if "file" in request.files:
            f = request.files["file"]
            fname = os.path.basename(f.filename or "uploaded.csv")
            content = f.read().decode("utf-8", errors="replace")
            with open(os.path.join(uploads_dir, fname), "w", encoding="utf-8") as out:
                out.write(content)
        else:
            body = request.get_json(silent=True) or {}
            content = str(body.get("csv_text", ""))
            fname = str(body.get("filename", "inline.csv"))
            mode = str(body.get("mode", mode))
            target_boat = str(body.get("target_boat", target_boat))
        if not content.strip():
            return _err("未收到有效的 CSV 文件内容")
        try:
            summary = mission.load_waypoints_csv_text(
                content, source=f"upload:{fname}", mode=mode, target_boat=target_boat
            )
            return jsonify({"ok": True, "mission": summary})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/upload_obstacles", methods=["POST"])
    def api_upload_obstacles():
        if "file" in request.files:
            f = request.files["file"]
            fname = os.path.basename(f.filename or "obstacles.yaml")
            content = f.read().decode("utf-8", errors="replace")
            with open(os.path.join(uploads_dir, fname), "w", encoding="utf-8") as out:
                out.write(content)
        else:
            body = request.get_json(silent=True) or {}
            content = str(body.get("yaml_text", ""))
            fname = str(body.get("filename", "obstacles.yaml"))
        if not content.strip():
            return _err("未收到有效的 YAML 内容")
        try:
            summary = mission.load_obstacles_yaml_text(content, source=f"upload:{fname}")
            return jsonify({"ok": True, "mission": summary})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/transform", methods=["POST"])
    def api_mission_transform():
        body = request.get_json(silent=True) or {}
        try:
            summary = mission.update_transform(body)
            val = controller.validate_plan()
            if not val["valid"]:
                return _err("变换后轨迹越界，已保留原计划")
            return jsonify({"ok": True, "mission": summary, "geofence_validation": val})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/mission/autofit", methods=["POST"])
    def api_mission_autofit():
        body = request.get_json(silent=True) or {}
        allow_rotate = bool(body.get("allow_rotate", True))
        allow_scale = bool(body.get("allow_scale", True))
        try:
            raw_pts = mission.get_raw_envelope_points()
            tf_updates = geofence.auto_fit_transform(
                raw_pts, allow_rotate=allow_rotate, allow_scale=allow_scale
            )
            summary = mission.update_transform(tf_updates)
            val = controller.validate_plan()
            if not val["valid"]:
                return _err("自动适配未通过完整轨迹校验，已保留原计划")
            return jsonify(
                {
                    "ok": True,
                    "applied_transform": tf_updates,
                    "mission": summary,
                    "geofence_validation": val,
                }
            )
        except Exception as exc:
            return _err(str(exc))

    # ------------------------------------------------------------------
    # 电子围栏
    # ------------------------------------------------------------------
    @app.route("/api/geofence/teach/start", methods=["POST"])
    def api_gf_teach_start():
        body = request.get_json(silent=True) or {}
        geofence.start_teaching(str(body.get("boat_id", "usv0")))
        return jsonify({"ok": True, "geofence": geofence.to_dict()})

    @app.route("/api/geofence/teach/finish", methods=["POST"])
    def api_gf_teach_finish():
        body = request.get_json(silent=True) or {}
        try:
            gf = geofence.finish_teaching(margin_m=body.get("margin_m", None))
            _persist_gf()
            return jsonify({"ok": True, "geofence": gf})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/teach/cancel", methods=["POST"])
    def api_gf_teach_cancel():
        geofence.cancel_teaching()
        return jsonify({"ok": True, "geofence": geofence.to_dict()})

    @app.route("/api/geofence/polygon", methods=["POST"])
    def api_gf_polygon():
        body = request.get_json(silent=True) or {}
        try:
            gf = geofence.set_from_polygon(
                body.get("points", []),
                margin_m=body.get("margin_m", None),
                source=str(body.get("source", "manual_polygon")),
            )
            _persist_gf()
            return jsonify({"ok": True, "geofence": gf})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/rectangle", methods=["POST"])
    def api_gf_rect():
        body = request.get_json(silent=True) or {}
        try:
            gf = geofence.set_from_rectangle(
                center_e=float(body.get("center_e", 22.0)),
                center_n=float(body.get("center_n", 0.0)),
                width_m=float(body.get("width_m", 58.0)),
                height_m=float(body.get("height_m", 24.0)),
                angle_deg=float(body.get("angle_deg", 0.0)),
                margin_m=body.get("margin_m", None),
            )
            _persist_gf()
            return jsonify({"ok": True, "geofence": gf})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/upload_csv", methods=["POST"])
    def api_gf_upload_csv():
        margin = request.form.get("margin_m", None)
        margin_f = float(margin) if margin not in (None, "") else None
        if "file" in request.files:
            f = request.files["file"]
            fname = os.path.basename(f.filename or "geofence.csv")
            text = f.read().decode("utf-8", errors="replace")
        else:
            body = request.get_json(silent=True) or {}
            text = str(body.get("csv_text", ""))
            fname = str(body.get("filename", "geofence.csv"))
            if "margin_m" in body and body["margin_m"] is not None:
                margin_f = float(body["margin_m"])
        try:
            gf = geofence.set_from_csv_text(
                text, mission.origin_lat, mission.origin_lon, margin_m=margin_f, source=f"csv:{fname}"
            )
            _persist_gf()
            return jsonify({"ok": True, "geofence": gf})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/config", methods=["POST"])
    def api_gf_config():
        body = request.get_json(silent=True) or {}
        try:
            if "margin_m" in body and body["margin_m"] is not None:
                geofence.set_margin(float(body["margin_m"]))
            if "enabled" in body and body["enabled"] is not None:
                geofence.set_enabled(bool(body["enabled"]))
            _persist_gf()
            return jsonify({"ok": True, "geofence": geofence.to_dict()})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/geofence/clear", methods=["POST"])
    def api_gf_clear():
        geofence.clear()
        _persist_gf()
        return jsonify({"ok": True, "geofence": geofence.to_dict()})

    # ------------------------------------------------------------------
    # 船队遥控、仿真控制与在线热配置（含 usv3 虚拟<->实船切换）
    # ------------------------------------------------------------------
    @app.route("/api/fleet/configure", methods=["POST"])
    def api_fleet_configure():
        body = request.get_json(silent=True) or {}
        bid = str(body.get("boat_id", "usv3"))
        if fleet.run_mode() != "real":
            return _err("请在实船模式中配置船端连接", 409)
        if bid not in cfg["fleet"]:
            return _err("未知船号")
        boat = cfg["fleet"][bid]
        mode = str(body.get("mode", boat["mode"]))
        ip = IPv4Address(str(body.get("host", boat["host"])).strip())
        port = int(body.get("agent_port", boat["agent_port"]))
        if mode not in ("real", "virtual") or not 0 < port <= 65535 or ip.is_multicast or ip.is_unspecified:
            return _err("船端地址、端口或模式无效")
        updates = dict(mode=mode, host=str(ip), agent_port=port)
        persist = body.get("persist") is True
        if persist:
            if not config_path or not os.path.isfile(config_path):
                return _err("未找到船队配置文件")
            # 只保存选中船的连接参数，不把会话中的临时标定或其他船的临时设置带入配置。
            with open(config_path, encoding="utf-8") as f:
                saved = yaml.safe_load(f)
            saved["fleet"][bid].update(updates)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                             dir=os.path.dirname(os.path.abspath(config_path))) as f:
                try:
                    yaml.safe_dump(saved, f, allow_unicode=True, sort_keys=False)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, config_path)
                finally:
                    if os.path.exists(f.name):
                        os.unlink(f.name)
        ok, msg = fleet.configure_boat(boat_id=bid, **updates)
        if ok and persist:
            msg += "（已保存）"
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/fleet/arm", methods=["POST"])
    def api_fleet_arm():
        body = request.get_json(silent=True) or {}
        bid = str(body.get("boat_id", "all"))
        if bid != "all" and bid not in cfg["fleet"]:
            return _err("未知船号")
        if not isinstance(body.get("arm"), bool):
            return _err("请明确指定上锁状态")
        arm = body["arm"]
        if arm and not fleet.is_sim():
            return _err("实船解锁请使用遥控器", 403)
        if bid == "all":
            msgs = [fleet.send_arm(b, arm)[1] for b in cfg.get("fleet", {})]
            return jsonify({"ok": True, "message": "; ".join(msgs)})
        ok, msg = fleet.send_arm(bid, arm)
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/fleet/mode", methods=["POST"])
    def api_fleet_mode():
        body = request.get_json(silent=True) or {}
        bid = str(body.get("boat_id", "all"))
        mode = str(body.get("mode", "")).upper()
        if bid != "all" and bid not in cfg["fleet"]:
            return _err("未知船号")
        if not fleet.is_sim():
            if mode != "HOLD":
                return _err("实船切换航行模式请使用遥控器", 403)
            with controller._lock:
                if controller.state in ("RUNNING", "STAGING", "RETURNING"):
                    controller.pause_mission()
                targets = list(cfg["fleet"]) if bid == "all" else [bid]
                controller._hold(targets)
            return jsonify({"ok": True, "message": "已请求 HOLD，请核对回执"})
        if bid == "all":
            msgs = [fleet.send_mode(b, mode)[1] for b in cfg.get("fleet", {})]
            return jsonify({"ok": True, "message": "; ".join(msgs)})
        ok, msg = fleet.send_mode(bid, mode)
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/sim/rc", methods=["POST"])
    def api_sim_rc():
        body = request.get_json(silent=True) or {}
        ok, msg = fleet.sim_set_rc(
            str(body.get("boat_id", "all")),
            ch5=body.get("ch5", None),
            ch6=body.get("ch6", None),
        )
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/sim/stick", methods=["POST"])
    def api_sim_stick():
        body = request.get_json(silent=True) or {}
        ok, msg = fleet.sim_set_stick(
            str(body.get("boat_id", "usv0")),
            throttle=float(body.get("throttle", 0.0)),
            steer=float(body.get("steer", 0.0)),
        )
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    @app.route("/api/sim/reset_to_start", methods=["POST"])
    def api_sim_reset_start():
        ok, msg = fleet.sim_teleport(mission.simulation_poses())
        if ok:
            controller.clear_trails()
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)

    # ------------------------------------------------------------------
    # 记录、历史回放器 API 与 4 面板分析图
    # ------------------------------------------------------------------
    @app.route("/api/records", methods=["GET"])
    def api_records_list():
        return jsonify({"ok": True, "records": recorder.list_records()})

    @app.route("/api/records/start", methods=["POST"])
    def api_records_start():
        name = recorder.start(mission.get_summary(), geofence.to_dict())
        return jsonify({"ok": True, "name": name})

    @app.route("/api/records/stop", methods=["POST"])
    def api_records_stop():
        name = recorder.stop()
        return jsonify({"ok": True, "name": name})

    @app.route("/api/records/<name>/replay", methods=["GET"])
    def api_records_replay(name: str):
        safe = os.path.basename(name)
        csv_path = os.path.join(recorder.records_dir, f"{safe}.csv")
        meta_path = os.path.join(recorder.records_dir, f"{safe}.meta.json")
        if not os.path.isfile(csv_path):
            return _err("找不到对应轨迹记录", 404)
        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
        frames = []
        with open(csv_path, "r", encoding="utf-8") as cf:
            for r in csv.DictReader(cf):
                boats_f = {}
                for bid in ("usv0", "usv1", "usv2", "usv3"):
                    if r.get(f"{bid}_e", "") != "" and r.get(f"{bid}_connected") != "0":
                        boats_f[bid] = {
                            "e": float(r[f"{bid}_e"]),
                            "n": float(r[f"{bid}_n"]),
                            "yaw": float(r.get(f"{bid}_yaw") or 0.0),
                            "spd": float(r.get(f"{bid}_spd") or 0.0),
                            "mode": r.get(f"{bid}_mode") or "",
                            "err": float(r[f"{bid}_err"]) if r.get(f"{bid}_err", "") != "" else None,
                        }
                frames.append(
                    {
                        "t": float(r.get("sim_time_s") or 0.0),
                        "state": r.get("state") or "",
                        "boats": boats_f,
                        "d01": float(r["d01_m"]) if r.get("d01_m", "") != "" else None,
                        "d12": float(r["d12_m"]) if r.get("d12_m", "") != "" else None,
                        "d20": float(r["d20_m"]) if r.get("d20_m", "") != "" else None,
                        "min_inter": float(r["min_inter_usv_m"]) if r.get("min_inter_usv_m", "") != "" else None,
                        "min_obs": float(r["min_obstacle_clr_m"]) if r.get("min_obstacle_clr_m", "") != "" else None,
                    }
                )
        return jsonify({"ok": True, "name": safe, "meta": meta, "frames": frames})

    @app.route("/api/records/<name>/plot", methods=["POST"])
    def api_records_plot(name: str):
        safe_name = os.path.basename(name)
        csv_path = os.path.join(recorder.records_dir, f"{safe_name}.csv")
        try:
            from tools.plot_formation import plot_formation_record
            out_png = plot_formation_record(csv_path)
            return jsonify(
                {
                    "ok": True,
                    "png_file": os.path.basename(out_png),
                    "url": f"/api/records/file/{os.path.basename(out_png)}",
                }
            )
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/records/file/<path:filename>", methods=["GET"])
    def api_records_file(filename: str):
        return send_from_directory(recorder.records_dir, os.path.basename(filename))

    # ------------------------------------------------------------------
    # 离线卫星地图瓦片代理与湖区预缓存
    # ------------------------------------------------------------------
    @app.route("/api/tiles/<source>/<int:z>/<int:x>/<int:y>.png", methods=["GET"])
    def api_tile(source: str, z: int, x: int, y: int):
        data = tiles.get_tile_bytes(source, z, x, y)
        if not data:
            return Response(status=404)
        return Response(data, mimetype="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @app.route("/api/tiles/prefetch", methods=["POST"])
    def api_tiles_prefetch():
        body = request.get_json(silent=True) or {}
        source = str(body.get("source", "esri_sat"))
        zooms = tuple(int(z) for z in body.get("zooms", [16, 17, 18]))
        radius = int(body.get("radius_tiles", 2))
        try:
            res = tiles.prefetch_area(mission.origin_lat, mission.origin_lon, source=source, zooms=zooms, radius_tiles=radius)
            return jsonify({"ok": True, "result": res, "stats": tiles.stats(), "message": f"预缓存完成: 新下载 {res['downloaded']} 张, 已缓存 {res['cached']} 张"})
        except Exception as exc:
            return _err(str(exc))

    @app.route("/api/tiles/stats", methods=["GET"])
    def api_tiles_stats():
        return jsonify({"ok": True, "stats": tiles.stats()})

    # ------------------------------------------------------------------
    # 全工况一键批量评测（独立无头仿真，绝不干扰实船）
    # ------------------------------------------------------------------
    @app.route("/api/benchmark/run", methods=["POST"])
    def api_benchmark_run():
        body = request.get_json(silent=True) or {}
        gen_gif = bool(body.get("generate_gif", True))
        sync_wait = bool(body.get("sync", False))
        with bench_lock:
            if bench_state["running"]:
                return _err("已有批量评测正在运行，请稍候")
            bench_state["running"] = True
            bench_state["error"] = ""

        def _worker():
            try:
                from tools.benchmark_runner import run_batch_benchmark
                rep = run_batch_benchmark(
                    base_dir=base_dir,
                    cfg=cfg,
                    controller_params=controller.get_params(),
                    disturbances=fleet.get_disturbances(),
                    output_root=recorder.records_dir,
                    generate_gif=gen_gif,
                )
                with bench_lock:
                    bench_state["last_report"] = rep
            except Exception as exc:
                with bench_lock:
                    bench_state["error"] = str(exc)
            finally:
                with bench_lock:
                    bench_state["running"] = False

        if sync_wait:
            _worker()
            with bench_lock:
                if bench_state["error"]:
                    return _err(bench_state["error"], 500)
                return jsonify({"ok": True, "report": bench_state["last_report"]})

        threading.Thread(target=_worker, name="BatchBenchmark", daemon=True).start()
        return jsonify({"ok": True, "message": "已启动 5 工况全自动无头评测（约需 5~10 秒），完成后自动展示对比图与 GIF"})

    @app.route("/api/benchmark/status", methods=["GET"])
    def api_benchmark_status():
        with bench_lock:
            return jsonify({"ok": True, **bench_state})

    @app.route("/api/benchmark/file/<run_id>/<path:filename>", methods=["GET"])
    def api_benchmark_file(run_id: str, filename: str):
        safe_run = os.path.basename(run_id)
        safe_fn = os.path.basename(filename)
        return send_from_directory(os.path.join(recorder.records_dir, safe_run), safe_fn)

    for rule in app.url_map.iter_rules():
        path = rule.rule
        if "POST" not in rule.methods or path == "/api/site/draft":
            continue
        if (path.startswith(("/api/geofence/", "/api/site/", "/api/buoys/"))
                or path in ("/api/origin", "/api/fleet/configure", "/api/sim/reset_to_start")
                or path.startswith("/api/mission/") and path.rsplit("/", 1)[1] not in {
                    "stage", "start", "pause", "stop", "emergency_hold", "return_to_dock", "reconfigure"}):
            app.view_functions[rule.endpoint] = planning_only(app.view_functions[rule.endpoint])
    return app
