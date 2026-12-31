"""
三船编队与单船轨迹加载器、预设生成器、障碍配置解析与几何变换管线。
完整兼容:
  - obstacles_3plus1_lake_trial.yaml
  - helical_3plus1_waypoints_5hz.csv / 20hz.csv (33列格式)
  - 通用编队 CSV 与单船 CSV (ENU 或 lat/lon)
  - 预设编队轨迹 (helical_3plus1 / triangle_line / triangle_rect / line_abreast / line_astern / wedge / circle_orbit)
  - 预设单船轨迹 (rectangle / circle / figure8 / line / custom_waypoints)
"""
import csv
import io
import math
import threading
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from core.v6_online import D0, END_X, IDS, NOMINAL, SCENARIOS, START_X
from core.route_planner import build_routes, sample_route
from core.geo import clamp, latlon_to_enu, rotate_2d, wrap_angle_rad


@dataclass
class MissionTransform:
    t_start_s: float = 0.0
    t_end_s: float = -1.0  # <= 0 表示完整时长
    length_scale: float = 1.0
    radius_scale: float = 1.0
    rotation_deg: float = 0.0
    offset_e_m: float = 0.0
    offset_n_m: float = 0.0
    time_scale: float = 1.0  # >1 更快, <1 更慢
    intruder_mode: str = "intruder_plus_buoy"
    enable_south_buoy: bool = False
    # 60s 含预规划避障轨迹 CSV 的双模式切换:
    #   "preplanned_track": 精确跟踪 CSV 预规划标准轨迹 + 近距防碰硬屏障 (默认，严格还原标准编队)
    #   "online_avoid": 跟踪标称螺旋轨迹(ref) + 在线 CBF/COLREGs 实时避障 (应对未知/临机入侵船)
    tracking_mode: str = "preplanned_track"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


def _sample_track(track: List[Dict[str, float]], t_s: float) -> Dict[str, float]:
    """按时间线性插值采样轨迹点。"""
    if not track:
        return {"t": t_s, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "yaw": 0.0, "speed": 0.0}
    if t_s <= track[0]["t"]:
        return dict(track[0])
    if t_s >= track[-1]["t"]:
        last = dict(track[-1])
        last["vx"] = 0.0
        last["vy"] = 0.0
        last["speed"] = 0.0
        return last
    # 二分查找
    lo, hi = 0, len(track) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if track[mid]["t"] <= t_s:
            lo = mid
        else:
            hi = mid
    p0, p1 = track[lo], track[hi]
    dt = max(1e-6, p1["t"] - p0["t"])
    a = clamp((t_s - p0["t"]) / dt, 0.0, 1.0)
    x = _lerp(p0["x"], p1["x"], a)
    y = _lerp(p0["y"], p1["y"], a)
    vx = _lerp(p0["vx"], p1["vx"], a)
    vy = _lerp(p0["vy"], p1["vy"], a)
    speed = math.hypot(vx, vy)
    yaw = math.atan2(vy, vx) if speed > 0.05 else p0["yaw"]
    return {"t": t_s, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": yaw, "speed": speed}


def _recompute_kinematics(pts: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """根据 (t, x, y) 差分重新计算速度、航向与速率。"""
    n = len(pts)
    if n == 0:
        return []
    out = [dict(p) for p in pts]
    if n == 1:
        out[0].update({"vx": 0.0, "vy": 0.0, "yaw": 0.0, "speed": 0.0})
        return out
    for i in range(n):
        if i == 0:
            dt = max(1e-4, out[1]["t"] - out[0]["t"])
            vx = (out[1]["x"] - out[0]["x"]) / dt
            vy = (out[1]["y"] - out[0]["y"]) / dt
        elif i == n - 1:
            dt = max(1e-4, out[i]["t"] - out[i - 1]["t"])
            vx = (out[i]["x"] - out[i - 1]["x"]) / dt
            vy = (out[i]["y"] - out[i - 1]["y"]) / dt
        else:
            dt = max(1e-4, out[i + 1]["t"] - out[i - 1]["t"])
            vx = (out[i + 1]["x"] - out[i - 1]["x"]) / dt
            vy = (out[i + 1]["y"] - out[i - 1]["y"]) / dt
        spd = math.hypot(vx, vy)
        yaw = math.atan2(vy, vx) if spd > 1e-3 else (out[i - 1]["yaw"] if i > 0 else 0.0)
        out[i]["vx"] = vx
        out[i]["vy"] = vy
        out[i]["speed"] = spd
        out[i]["yaw"] = yaw
    return out


def _polyline_to_timed_path(
    waypoints: Sequence[Tuple[float, float]],
    speed_mps: float = 1.15,
    dt_s: float = 0.2,
) -> List[Dict[str, float]]:
    """将折线航点按恒定速度重采样为等时间间隔 (t, x, y, vx, vy, yaw, speed) 轨迹。"""
    if len(waypoints) < 2:
        if not waypoints:
            return []
        return [{"t": 0.0, "x": waypoints[0][0], "y": waypoints[0][1], "vx": 0.0, "vy": 0.0, "yaw": 0.0, "speed": 0.0}]
    spd = max(0.2, float(speed_mps))
    cum_s = [0.0]
    for i in range(1, len(waypoints)):
        d = math.hypot(waypoints[i][0] - waypoints[i - 1][0], waypoints[i][1] - waypoints[i - 1][1])
        cum_s.append(cum_s[-1] + d)
    total_len = cum_s[-1]
    if total_len < 1e-3:
        return [{"t": 0.0, "x": waypoints[0][0], "y": waypoints[0][1], "vx": 0.0, "vy": 0.0, "yaw": 0.0, "speed": 0.0}]
    total_t = total_len / spd
    steps = max(2, int(math.ceil(total_t / dt_s)) + 1)
    samples: List[Dict[str, float]] = []
    seg_idx = 0
    for k in range(steps):
        t = min(total_t, k * dt_s)
        s = t * spd
        while seg_idx < len(cum_s) - 2 and cum_s[seg_idx + 1] < s:
            seg_idx += 1
        s0, s1 = cum_s[seg_idx], cum_s[seg_idx + 1]
        a = clamp((s - s0) / max(1e-6, s1 - s0), 0.0, 1.0)
        x = _lerp(waypoints[seg_idx][0], waypoints[seg_idx + 1][0], a)
        y = _lerp(waypoints[seg_idx][1], waypoints[seg_idx + 1][1], a)
        samples.append({"t": round(t, 4), "x": x, "y": y})
    return _recompute_kinematics(samples)


def _build_rigid_formation_from_center(
    center_track: List[Dict[str, float]],
    body_offsets: Dict[str, Tuple[float, float]],
    rotate_with_heading: bool = True,
) -> Dict[str, List[Dict[str, float]]]:
    """根据编队中心轨迹和各船在编队随动坐标系下的偏移 (forward_m, left_m) 生成多船轨迹。"""
    tracks: Dict[str, List[Dict[str, float]]] = {bid: [] for bid in body_offsets}
    for p in center_track:
        yaw = p["yaw"] if rotate_with_heading else 0.0
        for bid, (fx, fy) in body_offsets.items():
            ox, oy = rotate_2d(fx, fy, yaw)
            tracks[bid].append({"t": p["t"], "x": p["x"] + ox, "y": p["y"] + oy})
    return {bid: _recompute_kinematics(tr) for bid, tr in tracks.items()}


class MissionManager:
    """管理当前编队/单船任务、障碍物配置与几何变换，输出实时参考轨迹与静态浮标。"""

    def __init__(self, origin_lat: float, origin_lon: float):
        self._lock = threading.RLock()
        self.revision = 0
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)

        self.mission_mode: str = "formation"  # "formation" | "single"
        self.mission_name: str = "helical_3plus1"
        self.source_label: str = "preset"
        self.active_boats: List[str] = ["usv0", "usv1", "usv2"]
        self.single_target_boat: str = "usv0"

        # 原始未变换轨迹数据（ENU 米）
        self.raw_duration_s: float = 40.0
        self.raw_center: List[Dict[str, float]] = []
        self.raw_boats: Dict[str, List[Dict[str, float]]] = {}
        self.raw_ref_boats: Dict[str, List[Dict[str, float]]] = {}
        self.has_preplanned_avoidance: bool = False
        self.raw_intruders: Dict[str, List[Dict[str, float]]] = {}
        self.raw_phases: List[Tuple[float, str]] = []
        self.nominal_edge_length_m: float = 5.196

        # 障碍与场景 YAML 配置
        self.obstacles_config: Dict[str, Any] = {}
        self.obstacles_source: str = "default"

        # 变换参数
        self.transform = MissionTransform()

        # 变换后的最终执行数据
        self.duration_s: float = 40.0
        self.center_track: List[Dict[str, float]] = []
        self.boat_tracks: Dict[str, List[Dict[str, float]]] = {}
        self.intruder_track: List[Dict[str, float]] = []
        self.yaml_buoys: List[Dict[str, Any]] = []
        self.custom_buoys: List[Dict[str, Any]] = []
        self._custom_buoy_seq: int = 0
        self.buoys: List[Dict[str, Any]] = []

    def set_origin(self, lat: float, lon: float) -> None:
        self.origin_lat = float(lat)
        self.origin_lon = float(lon)

    # ------------------------------------------------------------------
    # 障碍配置文件加载 (obstacles_3plus1_lake_trial.yaml)
    # ------------------------------------------------------------------
    def load_obstacles_yaml_file(self, path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return self.load_obstacles_yaml_text(text, source=path)

    def load_obstacles_yaml_text(self, yaml_text: str, source: str = "uploaded_yaml") -> Dict[str, Any]:
        cfg = yaml.safe_load(yaml_text) or {}
        if not isinstance(cfg, dict):
            raise ValueError("障碍物 YAML 格式无效，根节点必须是字典")
        self.obstacles_config = cfg
        self.obstacles_source = source
        formation_cfg = cfg.get("formation", {})
        if "nominal_edge_length_m" in formation_cfg:
            self.nominal_edge_length_m = float(formation_cfg["nominal_edge_length_m"])
        self._rebuild_transformed()
        return self.get_summary()

    def clear_obstacles(self) -> Dict[str, Any]:
        with self._lock:
            self.obstacles_config = {}
            self.obstacles_source = ""
            self.yaml_buoys = []
            self._rebuild_transformed()
            return self.get_summary()

    # ------------------------------------------------------------------
    # 从 CSV 加载（支持 33 列 3+1 螺旋 CSV、通用编队 CSV、单船 CSV）
    # ------------------------------------------------------------------
    def load_waypoints_csv_file(
        self, path: str, mode: str = "auto", target_boat: str = "usv0"
    ) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return self.load_waypoints_csv_text(text, source=path, mode=mode, target_boat=target_boat)

    def load_waypoints_csv_text(
        self,
        csv_text: str,
        source: str = "uploaded_csv",
        mode: str = "auto",
        target_boat: str = "usv0",
        single_speed_mps: float = 1.15,
    ) -> Dict[str, Any]:
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        if not reader.fieldnames:
            raise ValueError("CSV 文件缺少表头")
        rows = list(reader)
        if len(rows) < 2:
            raise ValueError("CSV 航点数量不足（至少需要 2 行）")
        fields = {f.strip().lower(): f for f in reader.fieldnames if f}

        is_multi_usv = (
            "usv0_x_m" in fields
            and "usv0_y_m" in fields
            and "usv1_x_m" in fields
            and "usv2_x_m" in fields
        )

        if is_multi_usv and mode != "single":
            return self._parse_3plus1_csv(rows, fields, source)

        # 单船或通用坐标 CSV
        pts_enu: List[Tuple[float, float]] = []
        times: List[Optional[float]] = []
        for r in rows:
            try:
                t_val: Optional[float] = None
                for tk in ("time_s", "t_s", "t", "timestamp"):
                    if tk in fields and r[fields[tk]]:
                        t_val = float(r[fields[tk]])
                        break
                if "lat" in fields and "lon" in fields:
                    lat = float(r[fields["lat"]])
                    lon = float(r[fields["lon"]])
                    if abs(lat) > 0.1 and abs(lon) > 0.1:
                        pts_enu.append(latlon_to_enu(lat, lon, self.origin_lat, self.origin_lon))
                        times.append(t_val)
                elif "east_m" in fields and "north_m" in fields:
                    pts_enu.append((float(r[fields["east_m"]]), float(r[fields["north_m"]])))
                    times.append(t_val)
                elif "east" in fields and "north" in fields:
                    pts_enu.append((float(r[fields["east"]]), float(r[fields["north"]])))
                    times.append(t_val)
                elif "x" in fields and "y" in fields:
                    pts_enu.append((float(r[fields["x"]]), float(r[fields["y"]])))
                    times.append(t_val)
                elif "usv0_x_m" in fields and "usv0_y_m" in fields:
                    pts_enu.append((float(r[fields["usv0_x_m"]]), float(r[fields["usv0_y_m"]])))
                    times.append(t_val)
            except (ValueError, TypeError):
                continue

        if len(pts_enu) < 2:
            raise ValueError("未能从 CSV 中解析出足够的有效坐标点")

        # 判断是否自带单调递增相对时间
        if all(t is not None for t in times) and times[-1] > times[0]:
            t0 = float(times[0])
            timed = _recompute_kinematics(
                [{"t": float(times[i]) - t0, "x": pts_enu[i][0], "y": pts_enu[i][1]} for i in range(len(pts_enu))]
            )
        else:
            timed = _polyline_to_timed_path(pts_enu, speed_mps=single_speed_mps, dt_s=0.2)

        if mode == "formation":
            # 用单船轨迹作为编队中心轨迹，套用等边三角形队形
            r = 3.0
            offsets = {
                "usv0": (r, 0.0),
                "usv1": (-0.5 * r, r * math.sqrt(3.0) / 2.0),
                "usv2": (-0.5 * r, -r * math.sqrt(3.0) / 2.0),
            }
            self.mission_mode = "formation"
            self.mission_name = "uploaded_center_triangle"
            self.source_label = source
            self.active_boats = ["usv0", "usv1", "usv2"]
            self.raw_center = timed
            self.raw_boats = _build_rigid_formation_from_center(timed, offsets, rotate_with_heading=True)
            self.raw_intruders = {}
            self.raw_duration_s = timed[-1]["t"]
            self.nominal_edge_length_m = round(r * math.sqrt(3.0), 3)
        else:
            self.mission_mode = "single"
            self.mission_name = "uploaded_single_csv"
            self.source_label = source
            self.single_target_boat = target_boat
            self.active_boats = [target_boat]
            self.raw_center = timed
            self.raw_boats = {target_boat: timed}
            self.raw_intruders = {}
            self.raw_duration_s = timed[-1]["t"]

        self.reset_transform_range()
        self._rebuild_transformed()
        return self.get_summary()

    def _parse_3plus1_csv(
        self, rows: List[Dict[str, str]], fields: Dict[str, str], source: str
    ) -> Dict[str, Any]:
        center: List[Dict[str, float]] = []
        boats: Dict[str, List[Dict[str, float]]] = {"usv0": [], "usv1": [], "usv2": []}
        ref_boats: Dict[str, List[Dict[str, float]]] = {"usv0": [], "usv1": [], "usv2": []}
        intruders: Dict[str, List[Dict[str, float]]] = {
            "csv_direct": [],
            "head_on": [],
            "starboard_crossing": [],
            "port_oblique": [],
        }
        phases: List[Tuple[float, str]] = []

        has_direct_intruder = (
            ("intruder_x_m" in fields and "intruder_y_m" in fields)
            or ("intr_x_m" in fields and "intr_y_m" in fields)
        )
        intr_prefix = "intruder" if ("intruder_x_m" in fields and "intruder_y_m" in fields) else "intr"
        has_ref_cols = all(f"{bid}_ref_x_m" in fields and f"{bid}_ref_y_m" in fields for bid in ("usv0", "usv1", "usv2"))
        has_phi_helix = ("xc_m" in fields and "yc_m" in fields and "phi_rad" in fields)
        synth_ref_from_phi = (not has_ref_cols) and has_phi_helix and has_direct_intruder

        time_col = "time_s" if "time_s" in fields else ("t_s" if "t_s" in fields else "")
        t0 = float(rows[0][fields[time_col]]) if time_col else 0.0
        # 5x25m PI-MAWM + CB-ISF 轨迹从首帧推算名义螺旋半径 (1.25 m)
        synth_r = 1.25
        if synth_ref_from_phi:
            try:
                synth_r = math.hypot(
                    float(rows[0][fields["usv0_x_m"]]) - float(rows[0][fields["xc_m"]]),
                    float(rows[0][fields["usv0_y_m"]]) - float(rows[0][fields["yc_m"]]),
                )
                if synth_r < 0.2:
                    synth_r = 1.25
            except (ValueError, TypeError):
                synth_r = 1.25

        for idx, r in enumerate(rows):
            t = (float(r[fields[time_col]]) - t0) if time_col else idx * 0.2
            if "mission_phase" in fields and r[fields["mission_phase"]]:
                phases.append((t, str(r[fields["mission_phase"]]).strip()))
            u_xs, u_ys = [], []
            for bid in ("usv0", "usv1", "usv2"):
                x = float(r[fields[f"{bid}_x_m"]])
                y = float(r[fields[f"{bid}_y_m"]])
                u_xs.append(x)
                u_ys.append(y)
                vx = float(r[fields[f"{bid}_vx_mps"]]) if f"{bid}_vx_mps" in fields else 0.0
                vy = float(r[fields[f"{bid}_vy_mps"]]) if f"{bid}_vy_mps" in fields else 0.0
                spd = float(r[fields[f"{bid}_speed_mps"]]) if f"{bid}_speed_mps" in fields else math.hypot(vx, vy)
                if f"{bid}_heading_rad" in fields:
                    yaw = float(r[fields[f"{bid}_heading_rad"]])
                elif f"{bid}_psi_rad" in fields:
                    yaw = float(r[fields[f"{bid}_psi_rad"]])
                elif f"{bid}_course_rad" in fields:
                    yaw = float(r[fields[f"{bid}_course_rad"]])
                else:
                    yaw = math.atan2(vy, vx) if spd > 1e-3 else 0.0
                boats[bid].append({"t": t, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": yaw, "speed": spd})
                if has_ref_cols:
                    rx = float(r[fields[f"{bid}_ref_x_m"]])
                    ry = float(r[fields[f"{bid}_ref_y_m"]])
                    ref_boats[bid].append({"t": t, "x": rx, "y": ry})

            if "center_x_m" in fields and "center_y_m" in fields:
                cx, cy = float(r[fields["center_x_m"]]), float(r[fields["center_y_m"]])
            elif "xc_m" in fields and "yc_m" in fields:
                cx, cy = float(r[fields["xc_m"]]), float(r[fields["yc_m"]])
            else:
                cx, cy = sum(u_xs) / 3.0, sum(u_ys) / 3.0
            center.append({"t": t, "x": cx, "y": cy})

            if synth_ref_from_phi:
                phi = float(r[fields["phi_rad"]])
                for b_idx, bid in enumerate(("usv0", "usv1", "usv2")):
                    ang = phi + b_idx * (2.0 * math.pi / 3.0)
                    ref_boats[bid].append({"t": t, "x": cx + synth_r * math.cos(ang), "y": cy + synth_r * math.sin(ang)})

            # 解析单列直接入侵船（60s 长轨迹 intruder_* 或 5x25m 场景 intr_*）或三列模式入侵船（40s 基准）
            if has_direct_intruder:
                ix = float(r[fields[f"{intr_prefix}_x_m"]])
                iy = float(r[fields[f"{intr_prefix}_y_m"]])
                ivx = float(r[fields[f"{intr_prefix}_vx_mps"]]) if f"{intr_prefix}_vx_mps" in fields else 0.0
                ivy = float(r[fields[f"{intr_prefix}_vy_mps"]]) if f"{intr_prefix}_vy_mps" in fields else 0.0
                ispd = (
                    float(r[fields[f"{intr_prefix}_speed_mps"]])
                    if f"{intr_prefix}_speed_mps" in fields
                    else math.hypot(ivx, ivy)
                )
                if f"{intr_prefix}_course_rad" in fields:
                    iyaw = float(r[fields[f"{intr_prefix}_course_rad"]])
                elif f"{intr_prefix}_heading_rad" in fields:
                    iyaw = float(r[fields[f"{intr_prefix}_heading_rad"]])
                else:
                    iyaw = math.atan2(ivy, ivx) if ispd > 1e-3 else 0.0
                intruders["csv_direct"].append(
                    {"t": t, "x": ix, "y": iy, "vx": ivx, "vy": ivy, "yaw": iyaw, "speed": ispd}
                )

            intr_map = [
                ("head_on", "intruder_headon"),
                ("starboard_crossing", "intruder_crossing"),
                ("port_oblique", "intruder_oblique"),
            ]
            for mode_key, prefix in intr_map:
                if f"{prefix}_x_m" in fields and f"{prefix}_y_m" in fields:
                    ix = float(r[fields[f"{prefix}_x_m"]])
                    iy = float(r[fields[f"{prefix}_y_m"]])
                    ivx = float(r[fields[f"{prefix}_vx_mps"]]) if f"{prefix}_vx_mps" in fields else 0.0
                    ivy = float(r[fields[f"{prefix}_vy_mps"]]) if f"{prefix}_vy_mps" in fields else 0.0
                    ispd = math.hypot(ivx, ivy)
                    iyaw = math.atan2(ivy, ivx) if ispd > 1e-3 else 0.0
                    intruders[mode_key].append(
                        {"t": t, "x": ix, "y": iy, "vx": ivx, "vy": ivy, "yaw": iyaw, "speed": ispd}
                    )

        self.mission_mode = "formation"
        parts = source.replace("\\", "/").split("/")
        src_base = parts[-1].replace(".csv", "")
        if len(parts) >= 2 and parts[-2] in (
            "S1_head_on",
            "S2_starboard_oblique",
            "S3_head_on_weave",
            "formation_only_no_intruder",
        ):
            self.mission_name = f"5x25m_{parts[-2]}"
        else:
            self.mission_name = src_base if src_base else "helical_3plus1_csv"
        self.source_label = source
        self.active_boats = ["usv0", "usv1", "usv2"]
        self.raw_center = _recompute_kinematics(center)
        self.raw_boats = boats
        has_any_ref = has_ref_cols or synth_ref_from_phi
        self.raw_ref_boats = {bid: _recompute_kinematics(tr) for bid, tr in ref_boats.items()} if has_any_ref else {}
        self.has_preplanned_avoidance = bool(has_any_ref)
        self.raw_intruders = {k: v for k, v in intruders.items() if len(v) >= 2}
        if not phases and has_phi_helix:
            phases = [
                (0.0, "Act-I_Helical_Lock"),
                (12.0, "Act-II_Avoidance" if has_direct_intruder else "Act-II_Helical_Cruise"),
                (28.0, "Act-III_Triangle_Relock"),
            ]
        self.raw_phases = phases
        self.raw_duration_s = self.raw_center[-1]["t"]
        p0, p1 = boats["usv0"][0], boats["usv1"][0]
        self.nominal_edge_length_m = round(math.hypot(p0["x"] - p1["x"], p0["y"] - p1["y"]), 3)

        if has_direct_intruder and "csv_direct" in self.raw_intruders:
            self.transform.intruder_mode = "csv_direct"
        elif not self.raw_intruders:
            self.transform.intruder_mode = "none"
        elif self.transform.intruder_mode == "csv_direct":
            self.transform.intruder_mode = "intruder_plus_buoy"

        self.reset_transform_range()
        self._rebuild_transformed()
        return self.get_summary()

    # ------------------------------------------------------------------
    # 预设编队轨迹生成
    # ------------------------------------------------------------------
    def load_v6_scenario(self, name: str) -> Dict[str, Any]:
        """Identical eastbound nominal triangle in all cases. Only the separate
        boat-2 driver samples the encounter script. Times are in seconds.
        """
        if name not in SCENARIOS:
            raise ValueError("unknown v6 corridor scenario")
        center, intr = [], []
        boats = {b: [] for b in IDS}
        for k in range(361):
            t = k / 10.
            # Unit cruise with a one-second start and three-second stop.
            distance = (0.5*t*t if t < 1 else t-0.5 if t <= 33 else 34-(36-t)**2/6)
            x = START_X + (END_X-START_X)*distance/34
            center.append(dict(t=t, x=x, y=0.))
            for bid, (dx, dy) in zip(IDS, NOMINAL):
                boats[bid].append(dict(t=t, x=x+dx, y=dy))
            if name != "v6_nominal":
                u = t
                if name == "v6_braking_weave":
                    # Smoothly brake, wait and resume on a sinusoidal path.
                    if 11 < t < 13:
                        u = t - (t-11)**2/4
                    elif 13 <= t <= 15:
                        u = 12.
                    elif 15 < t < 17:
                        u = 12 + (t-15)**2/4
                    elif t >= 17:
                        u = t-4
                travel = min(20.6, 0.65*u)
                y = 0.
                if name == "v6_oblique":
                    y = -1.85+0.19*travel
                elif name == "v6_braking_weave":
                    y = 0.25*math.sin(0.72*travel)
                intr.append(dict(t=t, x=22.7-travel, y=y))
        with self._lock:
            self.mission_mode, self.mission_name = "formation", name
            self.source_label = "preset:"+name
            self.active_boats = list(IDS)
            self.raw_center = _recompute_kinematics(center)
            self.raw_boats = {b: _recompute_kinematics(track) for b, track in boats.items()}
            self.nominal_edge_length_m = D0
            self.raw_ref_boats, self.raw_phases = {}, []
            self.has_preplanned_avoidance = False
            self.raw_intruders = {"csv_direct": _recompute_kinematics(intr)} if intr else {}
            self.raw_duration_s = center[-1]["t"]
            self.transform = MissionTransform(intruder_mode="csv_direct" if intr else "none",
                                              tracking_mode="online_avoid")
            self._rebuild_transformed()
            return self.get_summary()

    def load_formation_preset(self, preset: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if preset in SCENARIOS:
            return self.load_v6_scenario(preset)
        p = params or {}
        dt = float(p.get("dt_s", 0.2))
        speed = float(p.get("speed_mps", 1.15))

        if preset == "helical_3plus1":
            duration = float(p.get("duration_s", 40.0))
            vx_c = float(p.get("center_vx", speed))
            vy_c = float(p.get("center_vy", 0.0))
            r = float(p.get("circumradius_m", 3.0))
            omega = float(p.get("angular_rate_radps", 0.16))
            phi0 = float(p.get("initial_phase_rad", 0.0))
            steps = int(round(duration / dt)) + 1
            center = []
            boats = {"usv0": [], "usv1": [], "usv2": []}
            for k in range(steps):
                t = round(min(duration, k * dt), 4)
                cx, cy = vx_c * t, vy_c * t
                center.append({"t": t, "x": cx, "y": cy})
                for idx, bid in enumerate(("usv0", "usv1", "usv2")):
                    ang = phi0 + omega * t + idx * (2.0 * math.pi / 3.0)
                    x = cx + r * math.cos(ang)
                    y = cy + r * math.sin(ang)
                    vx = vx_c - r * omega * math.sin(ang)
                    vy = vy_c + r * omega * math.cos(ang)
                    spd = math.hypot(vx, vy)
                    boats[bid].append(
                        {"t": t, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": math.atan2(vy, vx), "speed": spd}
                    )
            self.raw_center = _recompute_kinematics(center)
            self.raw_boats = boats
            self.nominal_edge_length_m = round(r * math.sqrt(3.0), 3)

        elif preset == "triangle_line":
            length = float(p.get("length_m", 46.0))
            r = float(p.get("circumradius_m", 3.2))
            center = _polyline_to_timed_path([(0.0, 0.0), (length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {
                "usv0": (r, 0.0),
                "usv1": (-0.5 * r, r * math.sqrt(3.0) / 2.0),
                "usv2": (-0.5 * r, -r * math.sqrt(3.0) / 2.0),
            }
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(r * math.sqrt(3.0), 3)

        elif preset == "triangle_rect":
            w = float(p.get("width_m", 36.0))
            h = float(p.get("height_m", 20.0))
            r = float(p.get("circumradius_m", 3.0))
            pts = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0)]
            center = _polyline_to_timed_path(pts, speed_mps=speed, dt_s=dt)
            offsets = {
                "usv0": (r, 0.0),
                "usv1": (-0.5 * r, r * math.sqrt(3.0) / 2.0),
                "usv2": (-0.5 * r, -r * math.sqrt(3.0) / 2.0),
            }
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(r * math.sqrt(3.0), 3)

        elif preset == "line_abreast":
            length = float(p.get("length_m", 46.0))
            spacing = float(p.get("spacing_m", 4.5))
            center = _polyline_to_timed_path([(0.0, 0.0), (length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {"usv0": (0.0, 0.0), "usv1": (0.0, spacing), "usv2": (0.0, -spacing)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(spacing, 3)

        elif preset == "line_astern":
            length = float(p.get("length_m", 46.0))
            spacing = float(p.get("spacing_m", 5.0))
            center = _polyline_to_timed_path([(0.0, 0.0), (length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {"usv0": (spacing, 0.0), "usv1": (0.0, 0.0), "usv2": (-spacing, 0.0)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(spacing, 3)

        elif preset == "wedge":
            length = float(p.get("length_m", 46.0))
            spacing = float(p.get("spacing_m", 4.2))
            center = _polyline_to_timed_path([(0.0, 0.0), (length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {"usv0": (spacing * 0.8, 0.0), "usv1": (-spacing * 0.8, spacing), "usv2": (-spacing * 0.8, -spacing)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(math.hypot(spacing * 1.6, spacing), 3)

        elif preset == "circle_orbit":
            orbit_r = float(p.get("orbit_radius_m", 10.0))
            duration = float(p.get("duration_s", 50.0))
            omega = speed / max(2.0, orbit_r)
            steps = int(round(duration / dt)) + 1
            center = []
            boats = {"usv0": [], "usv1": [], "usv2": []}
            for k in range(steps):
                t = round(min(duration, k * dt), 4)
                center.append({"t": t, "x": orbit_r, "y": 0.0})
                for idx, bid in enumerate(("usv0", "usv1", "usv2")):
                    ang = omega * t + idx * (2.0 * math.pi / 3.0)
                    x = orbit_r + orbit_r * math.cos(ang)
                    y = orbit_r * math.sin(ang)
                    vx = -orbit_r * omega * math.sin(ang)
                    vy = orbit_r * omega * math.cos(ang)
                    boats[bid].append(
                        {"t": t, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": math.atan2(vy, vx), "speed": speed}
                    )
            self.raw_center = _recompute_kinematics(center)
            self.raw_boats = boats
            self.nominal_edge_length_m = round(orbit_r * math.sqrt(3.0), 3)
        else:
            raise ValueError(f"不支持的编队预设: {preset}")

        self.mission_mode = "formation"
        self.mission_name = preset
        self.source_label = f"preset:{preset}"
        self.active_boats = ["usv0", "usv1", "usv2"]
        self.raw_ref_boats = {}
        self.has_preplanned_avoidance = False
        self.raw_phases = []
        self.raw_intruders = {}
        self.raw_duration_s = self.raw_center[-1]["t"]
        self.reset_transform_range()
        self._rebuild_transformed()
        return self.get_summary()

    # ------------------------------------------------------------------
    # 自由勾选参与船只 (1 / 2 / 3 / 4 条船任意组合，自动重映射当前任务)
    # ------------------------------------------------------------------
    def apply_boat_selection(self, boat_ids: Sequence[str]) -> Dict[str, Any]:
        if self.mission_mode == "routes":
            raise ValueError("请在分船航线中添加或清空对应船只的航点")
        allowed = ("usv0", "usv1", "usv2", "usv3")
        picked: List[str] = []
        for b in boat_ids:
            bs = str(b).strip()
            if bs in allowed and bs not in picked:
                picked.append(bs)
        if not picked:
            raise ValueError("请至少勾选 1 条船")

        with self._lock:
            n = len(picked)
            if n == 1:
                b0 = picked[0]
                if self.mission_mode == "single" and self.raw_boats:
                    src_tr = next(iter(self.raw_boats.values()))
                    self.single_target_boat = b0
                    self.active_boats = [b0]
                    self.raw_boats = {b0: src_tr}
                    self.raw_ref_boats = {}
                    self.raw_intruders = {}
                    self.has_preplanned_avoidance = False
                    self.mission_name = f"single({b0})"
                    self._rebuild_transformed()
                    return self.get_summary()
                return self.load_single_preset(b0, "rectangle", {"width_m": 16.0, "height_m": 5.0, "speed_mps": 0.65})

            if n == 2:
                b0, b1 = picked[0], picked[1]
                # 若当前已是双船编队，保留原轨迹直接重映射到新选的两条船
                if len(self.raw_boats) == 2 and self.mission_mode == "formation":
                    old_keys = list(self.raw_boats.keys())
                    self.raw_boats = {b0: self.raw_boats[old_keys[0]], b1: self.raw_boats[old_keys[1]]}
                    self.active_boats = [b0, b1]
                    base_name = self.mission_name.split("(")[0]
                    self.mission_name = f"{base_name}({b0}+{b1})"
                    self._rebuild_transformed()
                    return self.get_summary()
                return self.load_dual_preset(b0, b1, "dual_line_astern", {"spacing_m": 2.6, "speed_mps": 0.65})

            if n == 3:
                # 3 船编队：若当前已有 3 船轨迹则直接映射到勾选的 3 条船并关闭入侵船，否则生成 3 船旋转螺旋
                if len(self.raw_boats) >= 3 and self.mission_mode == "formation":
                    old_keys = list(self.raw_boats.keys())[:3]
                    self.raw_boats = {picked[i]: self.raw_boats[old_keys[i]] for i in range(3)}
                    if len(self.raw_ref_boats) >= 3:
                        rk = list(self.raw_ref_boats.keys())[:3]
                        self.raw_ref_boats = {picked[i]: self.raw_ref_boats[rk[i]] for i in range(3)}
                    self.active_boats = list(picked)
                    self.transform.intruder_mode = "none"
                    self._rebuild_transformed()
                    return self.get_summary()
                self.load_formation_preset("helical_3plus1", {"circumradius_m": 1.25, "duration_s": 40.0, "speed_mps": 0.5})
                old_keys = list(self.raw_boats.keys())[:3]
                self.raw_boats = {picked[i]: self.raw_boats[old_keys[i]] for i in range(3)}
                self.active_boats = list(picked)
                self.transform.intruder_mode = "none"
                self._rebuild_transformed()
                return self.get_summary()

            # 4 船勾选 (3+1 编队)：保留 usv0,usv1,usv2 为编队 + usv3 为入侵船
            if len(self.raw_boats) >= 3 and self.mission_mode == "formation":
                old_keys = list(self.raw_boats.keys())[:3]
                f_boats = [b for b in ("usv0", "usv1", "usv2") if b in picked]
                self.raw_boats = {f_boats[i]: self.raw_boats[old_keys[i]] for i in range(3)}
                if len(self.raw_ref_boats) >= 3:
                    rk = list(self.raw_ref_boats.keys())[:3]
                    self.raw_ref_boats = {f_boats[i]: self.raw_ref_boats[rk[i]] for i in range(3)}
                self.active_boats = f_boats
                if "csv_direct" in self.raw_intruders:
                    self.transform.intruder_mode = "csv_direct"
                self._rebuild_transformed()
                return self.get_summary()
            return self.load_formation_preset("helical_3plus1", {"circumradius_m": 1.25, "duration_s": 40.0, "speed_mps": 0.5})

    # ------------------------------------------------------------------
    # 双船编队外场试航预设（支持任选 2 条船，如 3号船 usv1 + 2号船 usv3）
    # ------------------------------------------------------------------
    def load_dual_preset(
        self,
        boat_a: str,
        boat_b: str,
        preset: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not boat_a or not boat_b or boat_a == boat_b:
            raise ValueError("双船编队必须选择两条不同的船")
        p = params or {}
        dt = float(p.get("dt_s", 0.2))
        speed = clamp(float(p.get("speed_mps", 0.65)), 0.25, 1.8)
        spacing = clamp(float(p.get("spacing_m", 2.6)), 1.4, 8.0)

        if preset == "dual_line_astern":
            length = clamp(float(p.get("length_m", 18.0)), 6.0, 60.0)
            half_s = spacing * 0.5
            center = _polyline_to_timed_path([(2.5 + half_s, 0.0), (2.5 + half_s + length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {boat_a: (half_s, 0.0), boat_b: (-half_s, 0.0)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(spacing, 3)

        elif preset == "dual_line_abreast":
            length = clamp(float(p.get("length_m", 18.0)), 6.0, 60.0)
            half_s = spacing * 0.5
            center = _polyline_to_timed_path([(2.5, 0.0), (2.5 + length, 0.0)], speed_mps=speed, dt_s=dt)
            offsets = {boat_a: (0.0, half_s), boat_b: (0.0, -half_s)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(spacing, 3)

        elif preset == "dual_rect":
            w = clamp(float(p.get("width_m", 16.0)), 6.0, 50.0)
            h = clamp(float(p.get("height_m", 6.0)), 3.0, 30.0)
            half_s = spacing * 0.5
            pts = [(3.0, -h * 0.5), (3.0 + w, -h * 0.5), (3.0 + w, h * 0.5), (3.0, h * 0.5), (3.0, -h * 0.5)]
            center = _polyline_to_timed_path(pts, speed_mps=speed, dt_s=dt)
            offsets = {boat_a: (half_s, 0.0), boat_b: (-half_s, 0.0)}
            self.raw_center = center
            self.raw_boats = _build_rigid_formation_from_center(center, offsets, rotate_with_heading=True)
            self.nominal_edge_length_m = round(spacing, 3)

        elif preset == "dual_helix":
            length = clamp(float(p.get("length_m", 20.0)), 8.0, 50.0)
            r = spacing * 0.5
            duration = max(20.0, length / max(0.35, speed))
            vx_c = length / duration
            omega = (2.0 * math.pi) / duration
            steps = int(round(duration / dt)) + 1
            center = []
            boats = {boat_a: [], boat_b: []}
            for k in range(steps):
                t = round(min(duration, k * dt), 4)
                cx, cy = 2.5 + vx_c * t, 0.0
                center.append({"t": t, "x": cx, "y": cy})
                for idx, bid in enumerate((boat_a, boat_b)):
                    ang = omega * t + idx * math.pi
                    x = cx + r * math.cos(ang)
                    y = cy + r * math.sin(ang)
                    vx = vx_c - r * omega * math.sin(ang)
                    vy = r * omega * math.cos(ang)
                    spd = math.hypot(vx, vy)
                    boats[bid].append(
                        {"t": t, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": math.atan2(vy, vx), "speed": spd}
                    )
            self.raw_center = _recompute_kinematics(center)
            self.raw_boats = boats
            self.nominal_edge_length_m = round(2.0 * r, 3)

        elif preset == "dual_circle":
            orbit_r = clamp(float(p.get("orbit_radius_m", max(2.2, spacing * 0.85))), 1.5, 18.0)
            duration = clamp(float(p.get("duration_s", 36.0)), 15.0, 90.0)
            omega = speed / max(1.5, orbit_r)
            steps = int(round(duration / dt)) + 1
            center = []
            boats = {boat_a: [], boat_b: []}
            cx0, cy0 = 3.0 + orbit_r, 0.0
            for k in range(steps):
                t = round(min(duration, k * dt), 4)
                center.append({"t": t, "x": cx0, "y": cy0})
                for idx, bid in enumerate((boat_a, boat_b)):
                    ang = omega * t + idx * math.pi
                    x = cx0 + orbit_r * math.cos(ang)
                    y = cy0 + orbit_r * math.sin(ang)
                    vx = -orbit_r * omega * math.sin(ang)
                    vy = orbit_r * omega * math.cos(ang)
                    boats[bid].append(
                        {"t": t, "x": x, "y": y, "vx": vx, "vy": vy, "yaw": math.atan2(vy, vx), "speed": speed}
                    )
            self.raw_center = _recompute_kinematics(center)
            self.raw_boats = boats
            self.nominal_edge_length_m = round(2.0 * orbit_r, 3)
        else:
            raise ValueError(f"不支持的双船编队预设: {preset}")

        self.mission_mode = "formation"
        self.mission_name = f"{preset}({boat_a}+{boat_b})"
        self.source_label = f"dual_preset:{preset}:{boat_a}+{boat_b}"
        self.active_boats = [boat_a, boat_b]
        self.raw_ref_boats = {}
        self.has_preplanned_avoidance = False
        self.raw_phases = []
        self.raw_intruders = {}
        self.transform.intruder_mode = "none"
        self.raw_duration_s = self.raw_center[-1]["t"]
        self.reset_transform_range()
        self._rebuild_transformed()
        return self.get_summary()

    # ------------------------------------------------------------------
    # 单船轨迹生成（预设 / 手动点击航点）
    # ------------------------------------------------------------------
    def load_routes(self, tracks):
        with self._lock:
            self.mission_mode = "routes"
            self.mission_name = "分船航线"
            self.source_label = "map"
            self.active_boats = list(tracks)
            self.single_target_boat = self.active_boats[0]
            self.raw_boats = tracks
            self.raw_ref_boats = {}
            self.raw_center = []
            self.raw_phases = []
            self.raw_intruders = {}
            self.has_preplanned_avoidance = False
            self.raw_duration_s = max(tr[-1]["t"] for tr in tracks.values())
            self._rebuild_transformed()
            return self.get_summary()

    def load_single_preset(
        self,
        boat_id: str,
        preset: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = params or {}
        speed = float(p.get("speed_mps", 1.15))
        dt = float(p.get("dt_s", 0.2))

        if preset == "rectangle":
            w = float(p.get("width_m", 30.0))
            h = float(p.get("height_m", 18.0))
            pts = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0)]
            track = _polyline_to_timed_path(pts, speed_mps=speed, dt_s=dt)
        elif preset == "circle":
            r = float(p.get("radius_m", 10.0))
            n_pts = 72
            pts = [(r + r * math.cos(2.0 * math.pi * i / n_pts), r * math.sin(2.0 * math.pi * i / n_pts)) for i in range(n_pts + 1)]
            track = _polyline_to_timed_path(pts, speed_mps=speed, dt_s=dt)
        elif preset == "figure8":
            rx = float(p.get("rx_m", 15.0))
            ry = float(p.get("ry_m", 8.0))
            n_pts = 96
            pts = []
            for i in range(n_pts + 1):
                th = 2.0 * math.pi * i / n_pts
                pts.append((rx + rx * math.sin(th), ry * math.sin(th) * math.cos(th) * 2.0))
            track = _polyline_to_timed_path(pts, speed_mps=speed, dt_s=dt)
        elif preset == "line":
            length = float(p.get("length_m", 35.0))
            track = _polyline_to_timed_path([(0.0, 0.0), (length, 0.0)], speed_mps=speed, dt_s=dt)
        elif preset == "custom_waypoints":
            return self.load_routes(build_routes({
                boat_id: {"points": p.get("waypoints"), "speed_mps": speed}
            }))
        else:
            raise ValueError(f"不支持的单船预设: {preset}")

        self.mission_mode = "single"
        self.mission_name = f"single_{preset}"
        self.source_label = f"single:{boat_id}:{preset}"
        self.single_target_boat = boat_id
        self.active_boats = [boat_id]
        self.raw_center = track
        self.raw_boats = {boat_id: track}
        self.raw_ref_boats = {}
        self.has_preplanned_avoidance = False
        self.raw_phases = []
        self.raw_intruders = {}
        self.raw_duration_s = track[-1]["t"]
        self.reset_transform_range()
        self._rebuild_transformed()
        return self.get_summary()

    # ------------------------------------------------------------------
    # 变换参数更新与重建
    # ------------------------------------------------------------------
    def reset_transform_range(self) -> None:
        self.transform.t_start_s = 0.0
        self.transform.t_end_s = round(self.raw_duration_s, 2)

    def update_transform(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if self.mission_mode == "routes":
            raise ValueError("地图航点已固定，请在分船航线中编辑或先切回预设再变换")
        for key in (
            "t_start_s",
            "t_end_s",
            "length_scale",
            "radius_scale",
            "rotation_deg",
            "offset_e_m",
            "offset_n_m",
            "time_scale",
            "intruder_mode",
            "enable_south_buoy",
            "tracking_mode",
        ):
            if key in updates and updates[key] is not None:
                val = updates[key]
                if key in ("intruder_mode", "tracking_mode"):
                    setattr(self.transform, key, str(val))
                elif key == "enable_south_buoy":
                    setattr(self.transform, key, bool(val))
                else:
                    if not math.isfinite(float(val)):
                        raise ValueError("变换参数必须为有限数值")
                    setattr(self.transform, key, float(val))

        self.transform.t_start_s = clamp(self.transform.t_start_s, 0.0, max(0.0, self.raw_duration_s - 1.0))
        if self.transform.t_end_s <= 0 or self.transform.t_end_s > self.raw_duration_s:
            self.transform.t_end_s = self.raw_duration_s
        self.transform.t_end_s = max(self.transform.t_start_s + 1.0, self.transform.t_end_s)
        self.transform.length_scale = clamp(self.transform.length_scale, 0.05, 2.5)
        self.transform.radius_scale = clamp(self.transform.radius_scale, 0.05, 2.5)
        self.transform.time_scale = clamp(self.transform.time_scale, 0.25, 2.5)
        self._rebuild_transformed()
        return self.get_summary()

    def _transform_point_xy(
        self,
        x: float,
        y: float,
        cx: float,
        cy: float,
        use_separate_radius: bool = True,
    ) -> Tuple[float, float]:
        tf = self.transform
        ang = math.radians(tf.rotation_deg)
        if use_separate_radius:
            sx = cx * tf.length_scale + (x - cx) * tf.radius_scale
            sy = cy * tf.length_scale + (y - cy) * tf.radius_scale
        else:
            sx = x * tf.length_scale
            sy = y * tf.length_scale
        rx, ry = rotate_2d(sx, sy, ang)
        return rx + tf.offset_e_m, ry + tf.offset_n_m

    def _build_raw_intruder_from_yaml(self, mode_key: str) -> List[Dict[str, float]]:
        dyn = self.obstacles_config.get("dynamic_intruder_usv", {})
        modes = dyn.get("modes", {})
        mcfg = modes.get(mode_key)
        if not mcfg:
            return []
        if "uses_intruder_mode" in mcfg:
            mcfg = modes.get(mcfg["uses_intruder_mode"], {})
        if not mcfg or "start_pos_enu_m" not in mcfg or "velocity_enu_mps" not in mcfg:
            return []
        sx, sy = float(mcfg["start_pos_enu_m"][0]), float(mcfg["start_pos_enu_m"][1])
        vx, vy = float(mcfg["velocity_enu_mps"][0]), float(mcfg["velocity_enu_mps"][1])
        spd = math.hypot(vx, vy)
        yaw = math.atan2(vy, vx) if spd > 1e-3 else 0.0
        dt = 0.2
        steps = int(round(self.raw_duration_s / dt)) + 1
        pts = []
        for k in range(steps):
            t = round(min(self.raw_duration_s, k * dt), 4)
            pts.append({"t": t, "x": sx + vx * t, "y": sy + vy * t, "vx": vx, "vy": vy, "yaw": yaw, "speed": spd})
        return pts

    def _rebuild_transformed(self) -> None:
        with self._lock:
            self._rebuild_transformed_unlocked()

    def _rebuild_transformed_unlocked(self) -> None:
        self.revision += 1
        if self.mission_mode == "routes":
            # 手点坐标已是地图 ENU。保留场地变换供切回预设使用。
            self.boat_tracks = self.raw_boats
            self.duration_s = self.raw_duration_s
            self.center_track = []
            self.intruder_track = []
            self._sync_buoys()
            return
        tf = self.transform
        t0 = tf.t_start_s
        t1 = tf.t_end_s if tf.t_end_s > t0 else self.raw_duration_s
        t_scale = max(0.25, tf.time_scale)

        # 1) 中心轨迹裁剪与变换
        sliced_center = [p for p in self.raw_center if t0 - 1e-6 <= p["t"] <= t1 + 1e-6]
        if len(sliced_center) < 2 and self.raw_center:
            sliced_center = [_sample_track(self.raw_center, t0), _sample_track(self.raw_center, t1)]

        new_center = []
        for p in sliced_center:
            tx, ty = self._transform_point_xy(p["x"], p["y"], p["x"], p["y"], use_separate_radius=False)
            new_center.append({"t": (p["t"] - t0) / t_scale, "x": tx, "y": ty})
        self.center_track = _recompute_kinematics(new_center)
        self.duration_s = self.center_track[-1]["t"] if self.center_track else 0.0

        # 2) 各船轨迹裁剪与变换（支持 60s CSV 的在线避障 ref 轨迹 / 预规划避障轨迹双模式）
        use_ref_source = (
            self.has_preplanned_avoidance
            and self.transform.tracking_mode == "online_avoid"
            and bool(self.raw_ref_boats)
        )
        source_boats = self.raw_ref_boats if use_ref_source else self.raw_boats
        self.boat_tracks = {}
        for bid in self.active_boats:
            raw_tr = source_boats.get(bid, [])
            sliced = [p for p in raw_tr if t0 - 1e-6 <= p["t"] <= t1 + 1e-6]
            if len(sliced) < 2 and raw_tr:
                sliced = [_sample_track(raw_tr, t0), _sample_track(raw_tr, t1)]
            out_tr = []
            for p in sliced:
                c_ref = _sample_track(self.raw_center, p["t"])
                tx, ty = self._transform_point_xy(
                    p["x"],
                    p["y"],
                    c_ref["x"],
                    c_ref["y"],
                    use_separate_radius=(self.mission_mode == "formation"),
                )
                out_tr.append({"t": (p["t"] - t0) / t_scale, "x": tx, "y": ty})
            self.boat_tracks[bid] = _recompute_kinematics(out_tr)

        # 3) 动态入侵船轨迹 (usv3)
        imode = tf.intruder_mode
        if "usv3" in self.active_boats or self.mission_mode != "formation" or imode in ("none", "", None):
            self.intruder_track = []
        else:
            effective_key = "head_on" if imode == "intruder_plus_buoy" else imode
            raw_intr = (
                self.raw_intruders.get(effective_key)
                or (self.raw_intruders.get("csv_direct") if imode == "csv_direct" else None)
                or self._build_raw_intruder_from_yaml(imode)
            )
            sliced_i = [p for p in raw_intr if t0 - 1e-6 <= p["t"] <= t1 + 1e-6]
            if len(sliced_i) < 2 and raw_intr:
                sliced_i = [_sample_track(raw_intr, t0), _sample_track(raw_intr, t1)]
            out_i = []
            for p in sliced_i:
                tx, ty = self._transform_point_xy(p["x"], p["y"], p["x"], p["y"], use_separate_radius=False)
                out_i.append({"t": (p["t"] - t0) / t_scale, "x": tx, "y": ty})
            self.intruder_track = _recompute_kinematics(out_i)

        # 4) 虚拟静态浮标 (YAML 浮标按相同变换 + 地图自定义浮标合并)
        self.yaml_buoys = []
        if self.mission_mode == "formation":
            dyn_modes = self.obstacles_config.get("dynamic_intruder_usv", {}).get("modes", {})
            active_names = set(dyn_modes.get(imode, {}).get("active_virtual_buoys", []))
            if tf.enable_south_buoy:
                active_names.add("buoy_south_flank_optional")
            for b in self.obstacles_config.get("virtual_static_obstacles", []):
                bname = str(b.get("id") or b.get("name") or "buoy")
                pos = b.get("position_enu_m") or b.get("pos_enu_m")
                if bname in active_names and pos and len(pos) >= 2:
                    bx, by = float(pos[0]), float(pos[1])
                    tx, ty = self._transform_point_xy(bx, by, bx, by, use_separate_radius=False)
                    self.yaml_buoys.append(
                        {
                            "id": bname,
                            "name": bname,
                            "source": "yaml",
                            "x": round(tx, 3),
                            "y": round(ty, 3),
                            "radius_m": float(b.get("radius_m", 0.7)),
                            "safety_buffer_m": float(b.get("safety_buffer_m", 0.5)),
                        }
                    )
        self._sync_buoys()

    def _sync_buoys(self) -> None:
        self.buoys = list(self.yaml_buoys) + list(self.custom_buoys)

    # ------------------------------------------------------------------
    # 交互式自定义虚拟浮标增删拖拽
    # ------------------------------------------------------------------
    def add_custom_buoy(
        self, x: float, y: float, radius_m: float = 0.8, safety_buffer_m: float = 0.6, name: str = ""
    ) -> Dict[str, Any]:
        self._custom_buoy_seq += 1
        bid = f"custom_buoy_{self._custom_buoy_seq}"
        b = {
            "id": bid,
            "name": name or f"浮标#{self._custom_buoy_seq}",
            "source": "custom",
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "radius_m": clamp(float(radius_m), 0.2, 10.0),
            "safety_buffer_m": clamp(float(safety_buffer_m), 0.1, 10.0),
        }
        self.custom_buoys.append(b)
        self._sync_buoys()
        return b

    def move_custom_buoy(
        self, buoy_id: str, x: float, y: float, radius_m: Optional[float] = None, safety_buffer_m: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        for b in self.custom_buoys:
            if b["id"] == buoy_id:
                b["x"] = round(float(x), 3)
                b["y"] = round(float(y), 3)
                if radius_m is not None:
                    b["radius_m"] = clamp(float(radius_m), 0.2, 10.0)
                if safety_buffer_m is not None:
                    b["safety_buffer_m"] = clamp(float(safety_buffer_m), 0.1, 10.0)
                self._sync_buoys()
                return b
        # 也允许在地图上微调 YAML 浮标位置（实验临时拖拽）
        for b in self.yaml_buoys:
            if b["id"] == buoy_id:
                b["x"] = round(float(x), 3)
                b["y"] = round(float(y), 3)
                self._sync_buoys()
                return b
        return None

    def delete_custom_buoy(self, buoy_id: str) -> bool:
        before = len(self.custom_buoys)
        self.custom_buoys = [b for b in self.custom_buoys if b["id"] != buoy_id]
        if len(self.custom_buoys) != before:
            self._sync_buoys()
            return True
        return False

    def clear_custom_buoys(self) -> None:
        self.custom_buoys = []
        self._sync_buoys()

    # ------------------------------------------------------------------
    # 查询与采样接口
    # ------------------------------------------------------------------
    def get_raw_envelope_points(self) -> List[Tuple[float, float]]:
        """返回当前时间窗口内的未变换轨迹外包点集（用于电子围栏自动适配计算）。"""
        t0 = self.transform.t_start_s
        t1 = self.transform.t_end_s if self.transform.t_end_s > t0 else self.raw_duration_s
        pts: List[Tuple[float, float]] = []
        tracks = self.raw_ref_boats if self.transform.tracking_mode == "online_avoid" and self.raw_ref_boats else self.raw_boats
        paths = [tracks.get(bid, []) for bid in self.active_boats]
        if self.intruder_track:
            mode = self.transform.intruder_mode
            key = "head_on" if mode == "intruder_plus_buoy" else mode
            paths.append(self.raw_intruders.get(key) or self._build_raw_intruder_from_yaml(mode))
        for tr in paths:
            for p in tr:
                if t0 - 1e-6 <= p["t"] <= t1 + 1e-6:
                    pts.append((p["x"], p["y"]))
            if tr:
                p_start = _sample_track(tr, t0)
                p_end = _sample_track(tr, t1)
                pts.append((p_start["x"], p_start["y"]))
                pts.append((p_end["x"], p_end["y"]))
        return pts

    def get_transformed_envelope_points(self) -> List[Tuple[float, float]]:
        # 围栏是凸多边形，校验每段的两个端点即可覆盖线性插值段。
        tracks = [self.boat_tracks.get(b, []) for b in self.active_boats]
        return [(p["x"], p["y"]) for tr in tracks + [self.intruder_track] for p in tr]

    def sample_center(self, t_s: float) -> Dict[str, float]:
        with self._lock:
            return _sample_track(self.center_track, t_s)

    def sample_boats(self, t_s: float) -> Dict[str, Dict[str, float]]:
        with self._lock:
            if self.mission_mode == "routes":
                return {bid: sample_route(self.boat_tracks[bid], t_s) for bid in self.active_boats}
            return {bid: _sample_track(self.boat_tracks.get(bid, []), t_s) for bid in self.active_boats}

    def sample_intruder(self, t_s: float) -> Optional[Dict[str, float]]:
        with self._lock:
            if not self.intruder_track:
                return None
            return _sample_track(self.intruder_track, t_s)

    def sample_phase(self, t_s: float) -> str:
        with self._lock:
            if not self.raw_phases:
                return ""
            raw_t = self.transform.t_start_s + t_s * max(0.25, self.transform.time_scale)
            lo, hi = 0, len(self.raw_phases) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.raw_phases[mid][0] <= raw_t:
                    lo = mid
                else:
                    hi = mid - 1
            return self.raw_phases[lo][1]

    def simulation_poses(self) -> Dict[str, Tuple[float, float, float]]:
        """Spawn only from t=0. Park inactive boat 2 away from nominal slots."""
        starts = self.get_start_positions()
        if self.intruder_track:
            starts["usv3"] = self.intruder_track[0]
        poses = {b: (p["x"], p["y"], p["yaw"]) for b, p in starts.items()}
        if self.mission_name == "v6_nominal" and "usv3" not in poses:
            poses["usv3"] = (12.5, 2.65, math.pi)
        return poses

    def get_start_positions(self) -> Dict[str, Dict[str, float]]:
        return self.sample_boats(0.0)

    def get_summary(self, downsample_max: int = 200) -> Dict[str, Any]:
        with self._lock:
            return self._get_summary_unlocked(downsample_max)

    def _get_summary_unlocked(self, downsample_max: int = 200) -> Dict[str, Any]:
        def _pack(tr: List[Dict[str, float]]) -> List[List[float]]:
            if not tr:
                return []
            step = max(1, len(tr) // downsample_max)
            sub = tr[::step]
            if sub[-1] is not tr[-1]:
                sub.append(tr[-1])
            return [[round(p["x"], 2), round(p["y"], 2)] for p in sub]

        # 计算变换后的总路径长度
        path_len = 0.0
        for i in range(1, len(self.center_track)):
            path_len += math.hypot(
                self.center_track[i]["x"] - self.center_track[i - 1]["x"],
                self.center_track[i]["y"] - self.center_track[i - 1]["y"],
            )

        return {
            "revision": self.revision,
            "routes": {bid: {"points": [[p["x"], p["y"]] for p in tr], "speed_mps": tr[0]["speed"]}
                       for bid, tr in self.boat_tracks.items()} if self.mission_mode == "routes" else {},
            "mission_mode": self.mission_mode,
            "mission_name": self.mission_name,
            "source_label": self.source_label,
            "obstacles_source": self.obstacles_source,
            "active_boats": list(self.active_boats),
            "single_target_boat": self.single_target_boat,
            "raw_duration_s": round(self.raw_duration_s, 2),
            "duration_s": round(self.duration_s, 2),
            "center_path_length_m": round(path_len, 2),
            "nominal_edge_length_m": round(self.nominal_edge_length_m * self.transform.radius_scale, 3),
            "has_preplanned_avoidance": self.has_preplanned_avoidance,
            "transform": self.transform.to_dict(),
            "center_preview": _pack(self.center_track),
            "boat_previews": {bid: _pack(tr) for bid, tr in self.boat_tracks.items()},
            "intruder_preview": _pack(self.intruder_track),
            "buoys": list(self.buoys),
        }
