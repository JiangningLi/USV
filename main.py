#!/usr/bin/env python3
"""
3+1 USV 编队轨迹控制与上位机地面站主入口。
用法:
  仿真模式: python3 main.py --sim --port 8090
  实船/混合模式: python3 main.py --real --port 8090
"""
from __future__ import annotations

import argparse
from werkzeug.serving import make_server
import os
import signal
import sys
import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.fleet_link import HitlFleetLink, RealFleetLink, SimFleetLink
from core.formation_controller import FormationController
from core.geofence import GeofenceManager
from core.mission_loader import MissionManager
from core.recorder import FormationRecorder
from gcs.server import create_app


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_experiment_fence(cfg: dict, geofence: GeofenceManager, path: str) -> dict | None:
    if cfg.get("lock_experiment_geofence", False):
        experiment = cfg["experiment"]
        geofence.set_from_polygon(experiment["outer_polygon_m"], experiment["inner_margin_m"],
                                   source="yaml:locked_v6")
        return None
    return geofence.load_from_file(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="3+1 USV 编队轨迹控制与上位机地面站")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--sim", action="store_true", help="启动 6-DOF 3D 水动力学仿真模式 (默认)")
    mode_grp.add_argument("--hitl", action="store_true", help="启动四船硬件在环 HITL + 3D 水动力学联合仿真模式")
    mode_grp.add_argument("--real", action="store_true", help="启动实船/混合模式 (连接机载 MAVROS Agent)")
    parser.add_argument("--config", default=os.path.join(BASE_DIR, "config.yaml"), help="配置文件路径")
    parser.add_argument("--host", default="", help="Web GCS 监听地址")
    parser.add_argument("--port", type=int, default=0, help="Web GCS 监听端口")
    args = parser.parse_args()

    run_mode = "real" if args.real else ("hitl" if args.hitl else "sim")
    cfg = load_config(args.config)
    host = args.host or str(cfg.get("gcs", {}).get("host", "127.0.0.1"))
    port = args.port or int(cfg.get("gcs", {}).get("port", 8090))

    origin_lat = float(cfg["origin"]["lat"])
    origin_lon = float(cfg["origin"]["lon"])

    mission = MissionManager(origin_lat, origin_lon)
    data_cfg = cfg.get("data", {})
    obs_rel = str(data_cfg.get("default_obstacles_yaml", "") or "").strip()
    yaml_path = os.path.join(BASE_DIR, obs_rel) if obs_rel else ""
    csv_path = os.path.join(
        BASE_DIR,
        data_cfg.get("default_waypoints_csv", "data/field_trial_5x25m/csv/S1_head_on/combined_3plus1_avoided_50hz.csv"),
    )

    if yaml_path and os.path.isfile(yaml_path):
        mission.load_obstacles_yaml_file(yaml_path)
    if data_cfg.get("default_scenario"):
        mission.load_v6_scenario(data_cfg["default_scenario"])
    elif os.path.isfile(csv_path):
        mission.load_waypoints_csv_file(csv_path, mode="auto")
    else:
        raise SystemExit(f"找不到配置的航点文件 {csv_path}")

    geofence = GeofenceManager(
        default_margin_m=float(cfg.get("controller", {}).get("geofence_default_margin_m", 0.5))
    )
    # 模拟环境与实船标定互相隔离。
    gf_name = "saved_geofence.json" if run_mode == "real" else f"saved_geofence_{run_mode}.json"
    gf_save_path = os.path.join(BASE_DIR, "data", gf_name)
    restored_origin = load_experiment_fence(cfg, geofence, gf_save_path)
    if restored_origin and "lat" in restored_origin and "lon" in restored_origin:
        mission.set_origin(restored_origin["lat"], restored_origin["lon"])
        if geofence.alignment:
            mission.update_transform(geofence.alignment)
        cfg["origin"]["lat"] = restored_origin["lat"]
        cfg["origin"]["lon"] = restored_origin["lon"]
    elif not geofence.enabled:
        gf_yaml_rel = str(data_cfg.get("default_geofence_yaml", "") or "").strip()
        gf_yaml_path = os.path.join(BASE_DIR, gf_yaml_rel) if gf_yaml_rel else ""
        if gf_yaml_path and os.path.isfile(gf_yaml_path):
            with open(gf_yaml_path, "r", encoding="utf-8") as gf_f:
                gf_doc = yaml.safe_load(gf_f) or {}
            gf_node = gf_doc.get("geofence", {})
            poly = gf_node.get("polygon_centered_ccw_m") or []
            if len(poly) >= 4:
                # 去掉首尾闭合重复点
                pts = [(float(p[0]), float(p[1])) for p in poly]
                if len(pts) >= 4 and abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
                    pts = pts[:-1]
                margin_m = float(gf_node.get("inner_safety_buffer_m", 0.5))
                geofence.set_from_polygon(pts, margin_m=margin_m, source=f"yaml:{gf_node.get('name', '5x25m')}")

    records_dir = os.path.join(BASE_DIR, data_cfg.get("records_dir", "records"))
    recorder = FormationRecorder(records_dir)

    if run_mode == "real":
        fleet = RealFleetLink(cfg)
    elif run_mode == "hitl":
        fleet = HitlFleetLink(cfg)
    else:
        fleet = SimFleetLink(cfg)
    # 仿真/HITL 启动时直接将虚拟船初始化在 t=0 标准起航位
    if run_mode in ("sim", "hitl"):
        fleet.sim_teleport(mission.simulation_poses())
    controller = FormationController(cfg, fleet, mission, geofence, recorder)

    app = create_app(
        BASE_DIR,
        cfg,
        fleet,
        mission,
        geofence,
        controller,
        recorder,
        config_path=args.config,
        geofence_save_path=gf_save_path,
    )

    def _shutdown(*_args):
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    mode_labels = {
        "sim": "SIM 6-DOF 3D水动力学仿真模式",
        "hitl": "HITL 四船硬件在环 + 6-DOF 3D水动力学模式 (真遥控/真飞控/真Jetson)",
        "real": "REAL 实船模式",
    }
    mode_str = mode_labels[run_mode]
    # Web 端口占用时，在打开船队链路之前退出。
    server = make_server(host, port, app, threaded=True)
    print(f"============================================================")
    print(f" 3+1 USV 编队轨迹控制与地面站 已启动 [{mode_str}]")
    print(f" 上位机访问地址: http://{host}:{port}")
    print(f" 默认加载任务: {mission.mission_name} ({mission.duration_s:.1f}s)")
    print(f"============================================================")

    try:
        fleet.start()
        if not fleet.is_sim():
            app.extensions["qgc_bridge"].start()
        controller.start()
        server.serve_forever()
    finally:
        server.server_close()
        controller.stop()
        try:
            if controller.state in ("STAGING", "RUNNING", "RETURNING"):
                controller.emergency_hold("上位机退出")
            recorder.stop()
        finally:
            app.extensions["qgc_bridge"].stop()
            fleet.stop()


if __name__ == "__main__":
    main()
