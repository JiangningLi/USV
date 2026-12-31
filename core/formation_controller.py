"""
三船编队与单船任务协同控制器:
  - 状态机: IDLE -> STAGING -> RUNNING -> COMPLETED / PAUSED / PAUSED_BY_RC / EMERGENCY_HOLD
  - CBF 风格速度屏障分布式避碰 (船间防碰 + 15m 感知掩码动态入侵船 COLREGs 绕行 + 静态浮标避障)
  - 电子围栏实时软约束 + 硬越界急停保护
  - 航行中动态变队形 (triangle / line_astern / line_abreast / wedge / nominal) 平滑过渡
  - 起航前自动体检 (Pre-flight Check)、参数在线热调、单船故障分级容错与语音告警事件
"""
import math
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from core.fleet_link import BaseFleetLink, BoatState, SimFleetLink
from core.geo import clamp, rotate_2d, wrap_angle_deg
from core.geofence import GeofenceManager, polygon_centroid
from core.mission_loader import MissionManager
from core.route_planner import check_routes
from core.v6_online import END_X, IDS, NOMINAL, OUTER, SCENARIOS, START_X, Limits, V6OnlineController, geometry
from core.v4_online_controller import V4OnlineFormationController


class FormationController:
    def __init__(
        self,
        cfg: Dict[str, Any],
        fleet: BaseFleetLink,
        mission: MissionManager,
        geofence: GeofenceManager,
        recorder: Any = None,
    ):
        self.cfg = cfg
        self.fleet = fleet
        self.mission = mission
        self.geofence = geofence
        self.recorder = recorder

        c = cfg.get("controller", {})
        self.control_hz = float(c.get("control_hz", 10.0))
        self.controller_mode: str = str(c.get("controller_mode", "classic"))
        if self.controller_mode not in ("classic", "v4_a1_drift", "v4_online", "v6_online"):
            self.controller_mode = "classic"
        bounds = dict(c.get("v6", {}))
        if self.controller_mode == "v6_online":
            bounds.setdefault("peer_m", c.get("inter_usv_safe_dist_m", 1.05))
            bounds.setdefault("intruder_margin_m", c.get("intruder_safe_margin_m", 0.48))
        self.v6_engine = V6OnlineController(Limits(**bounds))
        self._v6_revision = mission.revision
        speed_tau = float(cfg.get("sim", {}).get("speed_tau_s", 0.45))
        self.v4_engine = V4OnlineFormationController(speed_tau_s=speed_tau, control_hz=self.control_hz)
        self.v4_engine.estimator.enable_shear = (self.controller_mode != "v4_a1_drift")
        # Cache only immutable track samples. Apply the live morph anew on
        # each solve, and invalidate all samples whenever the track changes.
        self._v4_track_at = lru_cache(maxsize=32)(self.mission.sample_boats)
        self._v4_track_revision = self.mission.revision
        self._last_dispatched_vel: Dict[str, Tuple[float, float]] = {}
        self.staging_tol_m = float(c.get("staging_tolerance_m", 1.8))
        self.kp_pos = float(c.get("kp_pos", 0.95))
        self.lookahead_s = float(c.get("lookahead_s", 1.0))
        self.max_speed_mps = float(c.get("max_speed_mps", 2.0))
        self.staging_speed_mps = float(c.get("staging_speed_mps", 1.2))
        self.perception_mask_radius_m = float(c.get("perception_mask_radius_m", 15.0))
        self.inter_usv_safe_dist_m = float(c.get("inter_usv_safe_dist_m", 2.4))
        self.inter_usv_repulse_dist_m = float(c.get("inter_usv_repulse_dist_m", 4.0))
        self.intruder_safe_margin_m = float(c.get("intruder_safe_margin_m", 1.6))
        self.intruder_repulse_dist_m = float(c.get("intruder_repulse_dist_m", 7.5))
        self.buoy_repulse_margin_m = float(c.get("buoy_repulse_margin_m", 3.5))
        self.avoid_gain_usv = float(c.get("avoid_gain_usv", 2.2))
        self.avoid_gain_intruder = float(c.get("avoid_gain_intruder", 3.0))
        self.avoid_gain_buoy = float(c.get("avoid_gain_buoy", 2.6))
        self.colregs_starboard_bias = float(c.get("colregs_starboard_bias", 0.45))
        self.geofence_enforce_hold = bool(c.get("geofence_enforce_hold", True))
        self.fault_policy: str = str(c.get("fault_policy", "fleet_hold"))  # fleet_hold | single_hold_degrade
        self.low_battery_v: float = float(c.get("low_battery_v", 21.6))
        self.paused_from = ""
        self._hold_requests = {}
        self._validation_key = None
        self._validation = {}
        self.max_live_points = int(cfg.get("gcs", {}).get("max_live_points", 800))

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.state: str = "IDLE"
        self.auto_start_after_staging: bool = False
        self.sim_time_s: float = 0.0
        self.last_step_wall: float = 0.0
        self.status_message: str = "就绪"
        self.events: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._event_seq: int = 0
        self._last_voice_ts: Dict[str, float] = {}

        # 单船故障降级集合
        self.degraded_boats: Set[str] = set()

        # 安全返航目标点集合 (boat_id -> (e, n))
        self.dock_slots: Dict[str, Tuple[float, float]] = {}
        self._dock_arrived: Set[str] = set()
        # 集结到位迟滞集合：进入 <=0.35m 发送显式零速停桨，偏离 >0.50m 才重新逼近
        self._staging_arrived: Set[str] = set()

        # 航行中动态变队形状态
        self.morph_prev_shape: str = "nominal"
        self.morph_target_shape: str = "nominal"
        self.morph_prev_radius: float = 1.0
        self.morph_target_radius: float = 1.0
        self.morph_start_sim_t: float = 0.0
        self.morph_duration_s: float = 4.0

        self.live_trails: Dict[str, Deque[List[float]]] = {
            bid: deque(maxlen=self.max_live_points) for bid in cfg.get("fleet", {})
        }

        self.metrics: Dict[str, Any] = self._empty_metrics()
        self._run_min_inter_usv_m: float = 999.0
        self._run_min_obstacle_clearance_m: float = 999.0
        self._run_min_wall_clearance_m: float = 999.0
        self._run_err_sq_sum: float = 0.0
        self._run_err_count: int = 0
        self._gf_breach_s: Dict[str, float] = {}
        self._low_bat_s: Dict[str, float] = {}
        self._last_targets: Dict[str, Tuple[float, float]] = {}

    def _empty_metrics(self) -> Dict[str, Any]:
        return {
            "per_boat_err_m": {},
            "mean_err_m": 0.0,
            "max_err_m": 0.0,
            "run_rmse_m": 0.0,
            "edge_lengths_m": {},
            "edge_err_rms_m": 0.0,
            "min_inter_usv_m": 999.0,
            "min_intruder_clearance_m": 999.0,
            "min_buoy_clearance_m": 999.0,
            "min_obstacle_clearance_m": 999.0,
            "min_wall_clearance_m": 999.0,
            "run_min_inter_usv_m": 999.0,
            "run_min_obstacle_clearance_m": 999.0,
            "run_min_wall_clearance_m": 999.0,
            "protocol_audit": {},
            "controller_mode": self.controller_mode,
            "v4_online": self.v4_engine.get_telemetry(),
            "v6_online": {},
            "staging_ready": False,
            "staging_max_err_m": 0.0,
            "geofence_ok": True,
        }

    def _log_event(self, level: str, msg: str, voice_key: str = "", voice_text: str = "") -> None:
        self.status_message = msg
        now = time.time()
        spoken = ""
        if voice_text:
            last_t = self._last_voice_ts.get(voice_key or voice_text, 0.0)
            if now - last_t >= 4.0:
                self._last_voice_ts[voice_key or voice_text] = now
                spoken = voice_text
        self._event_seq += 1
        self.events.appendleft(
            {
                "seq": self._event_seq,
                "ts": time.strftime("%H:%M:%S"),
                "level": level,
                "msg": msg,
                "voice": spoken,
            }
        )

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="FormationController", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def clear_trails(self) -> None:
        with self._lock:
            for dq in self.live_trails.values():
                dq.clear()

    # ------------------------------------------------------------------
    # 控制与避障参数在线热调
    # ------------------------------------------------------------------
    def get_params(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "kp_pos": round(self.kp_pos, 3),
                "lookahead_s": round(self.lookahead_s, 3),
                "max_speed_mps": round(self.max_speed_mps, 3),
                "inter_usv_safe_dist_m": round(self.inter_usv_safe_dist_m, 3),
                "avoid_gain_usv": round(self.avoid_gain_usv, 3),
                "avoid_gain_intruder": round(self.avoid_gain_intruder, 3),
                "avoid_gain_buoy": round(self.avoid_gain_buoy, 3),
                "colregs_starboard_bias": round(self.colregs_starboard_bias, 3),
                "controller_mode": self.controller_mode,
                "fault_policy": self.fault_policy,
                "low_battery_v": round(self.low_battery_v, 2),
            }

    def update_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        float_limits = {
            "kp_pos": (0.2, 3.0),
            "lookahead_s": (0.25, 3.0),
            "max_speed_mps": (0.4, 3.0),
            "inter_usv_safe_dist_m": (0.85, 6.0),
            "avoid_gain_usv": (0.5, 5.0),
            "avoid_gain_intruder": (0.5, 6.0),
            "avoid_gain_buoy": (0.5, 6.0),
            "colregs_starboard_bias": (0.0, 1.2),
            "low_battery_v": (9.0, 24.0),
        }
        with self._lock:
            values = {}
            for k, (lo, hi) in float_limits.items():
                if k in updates and updates[k] is not None:
                    value = float(updates[k])
                    if not math.isfinite(value):
                        raise ValueError("控制参数必须是有限数值")
                    values[k] = clamp(value, lo, hi)
            if (self.mission.mission_mode == "routes" and self.state not in ("IDLE", "COMPLETED")
                    and any(k in values and values[k] != getattr(self, k)
                            for k in ("max_speed_mps", "inter_usv_safe_dist_m"))):
                raise ValueError("请停止分船任务后再调整限速或安全间距")
            new_mode = str(updates.get("controller_mode", self.controller_mode))
            if (new_mode != self.controller_mode and "v6_online" in (new_mode, self.controller_mode)
                    and self.state not in ("IDLE", "COMPLETED")):
                raise ValueError("请停止任务后切换 v6 控制器")
            for k, value in values.items():
                setattr(self, k, value)
            if "fault_policy" in updates and str(updates["fault_policy"]) in ("fleet_hold", "single_hold_degrade"):
                self.fault_policy = str(updates["fault_policy"])
            if new_mode in ("classic", "v4_a1_drift", "v4_online", "v6_online") and new_mode != self.controller_mode:
                if isinstance(self.fleet, SimFleetLink) and "v6_online" in (new_mode, self.controller_mode):
                    self.fleet.set_controller_profile(new_mode)
                self.controller_mode = new_mode
                self.v6_engine.reset()
                self.metrics.update(controller_mode=new_mode, v6_online={})
                self.v4_engine.reset()
                self.v4_engine.estimator.enable_shear = (new_mode != "v4_a1_drift")
            self._log_event(
                "info",
                f"控制/容错参数已在线更新 (ctrl={self.controller_mode}, policy={self.fault_policy}, kp={self.kp_pos:.2f})",
            )
            return self.get_params()

    # ------------------------------------------------------------------
    # 航行中动态变队形 (Reconfiguration)
    # ------------------------------------------------------------------
    def reconfigure_formation(
        self, shape: str, radius_scale: float = 1.0, transition_s: float = 4.0
    ) -> Tuple[bool, Dict[str, Any], str]:
        if self.controller_mode == "v6_online":
            return False, {}, "v6 由在线调节器控制队形"
        allowed = ("nominal", "triangle", "line_astern", "line_abreast", "wedge")
        if shape not in allowed:
            return False, {}, f"不支持的动态队形: {shape}"
        with self._lock:
            self.morph_prev_shape = self.morph_target_shape
            self.morph_prev_radius = self.morph_target_radius
            self.morph_target_shape = shape
            self.morph_target_radius = clamp(float(radius_scale), 0.5, 2.0)
            self.morph_start_sim_t = self.sim_time_s
            self.morph_duration_s = clamp(float(transition_s), 0.5, 12.0)
            self._log_event(
                "info",
                f"动态变队形 -> {shape} (半径倍率 {self.morph_target_radius:.2f}x, 过渡 {self.morph_duration_s:.1f}s)",
                voice_key="morph",
                voice_text=f"正在平滑切换队形为{shape}",
            )
            return True, self.get_morph_state(), self.status_message

    def get_morph_state(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "shape": self.morph_target_shape,
                "radius_scale": round(self.morph_target_radius, 2),
                "transition_s": round(self.morph_duration_s, 1),
            }

    def _reset_morph(self) -> None:
        self.morph_prev_shape = "nominal"
        self.morph_target_shape = "nominal"
        self.morph_prev_radius = 1.0
        self.morph_target_radius = 1.0
        self.morph_start_sim_t = 0.0

    def _shape_offset_enu(
        self, shape: str, bid: str, radius_scale: float, center_yaw: float, raw_ref: Dict[str, float], center_ref: Dict[str, float]
    ) -> Tuple[float, float]:
        if shape == "nominal":
            return (
                (raw_ref["x"] - center_ref["x"]) * radius_scale,
                (raw_ref["y"] - center_ref["y"]) * radius_scale,
            )
        r = self.mission.nominal_edge_length_m / math.sqrt(3) * self.mission.transform.radius_scale * radius_scale
        if len(self.mission.active_boats) == 2:
            b0, b1 = self.mission.active_boats[0], self.mission.active_boats[1]
            sp = max(1.8, self.mission.nominal_edge_length_m * self.mission.transform.radius_scale * radius_scale)
            if shape == "line_astern":
                body = {b0: (sp * 0.5, 0.0), b1: (-sp * 0.5, 0.0)}.get(bid, (0.0, 0.0))
            elif shape == "line_abreast":
                body = {b0: (0.0, sp * 0.5), b1: (0.0, -sp * 0.5)}.get(bid, (0.0, 0.0))
            elif shape == "wedge":
                body = {b0: (sp * 0.4, sp * 0.35), b1: (-sp * 0.4, -sp * 0.35)}.get(bid, (0.0, 0.0))
            else:
                body = {b0: (sp * 0.5, 0.0), b1: (-sp * 0.5, 0.0)}.get(bid, (0.0, 0.0))
            return rotate_2d(body[0], body[1], center_yaw)
        if shape == "triangle":
            body = {
                "usv0": (r, 0.0),
                "usv1": (-0.5 * r, r * math.sqrt(3.0) / 2.0),
                "usv2": (-0.5 * r, -r * math.sqrt(3.0) / 2.0),
            }.get(bid, (0.0, 0.0))
        elif shape == "line_astern":
            sp = max(3.2, r * 1.45)
            body = {"usv0": (sp, 0.0), "usv1": (0.0, 0.0), "usv2": (-sp, 0.0)}.get(bid, (0.0, 0.0))
        elif shape == "line_abreast":
            sp = max(3.2, r * 1.4)
            body = {"usv0": (0.0, 0.0), "usv1": (0.0, sp), "usv2": (0.0, -sp)}.get(bid, (0.0, 0.0))
        elif shape == "wedge":
            sp = max(3.0, r * 1.35)
            body = {"usv0": (sp * 0.85, 0.0), "usv1": (-sp * 0.85, sp), "usv2": (-sp * 0.85, -sp)}.get(bid, (0.0, 0.0))
        else:
            body = (0.0, 0.0)
        return rotate_2d(body[0], body[1], center_yaw)

    def _apply_morph_refs(self, raw_refs: Dict[str, Dict[str, float]], t_s: float) -> Dict[str, Dict[str, float]]:
        if (
            self.mission.mission_mode != "formation"
            or (self.morph_target_shape == "nominal" and self.morph_prev_shape == "nominal" and abs(self.morph_target_radius - 1.0) < 1e-3 and abs(self.morph_prev_radius - 1.0) < 1e-3)
        ):
            return raw_refs
        center = self.mission.sample_center(t_s)
        prog = clamp((t_s - self.morph_start_sim_t) / max(0.5, self.morph_duration_s), 0.0, 1.0)
        alpha = 0.5 - 0.5 * math.cos(math.pi * prog)
        alpha_dot = 0.5 * math.pi * math.sin(math.pi * prog) / self.morph_duration_s
        # Rigid offsets rotate with the centre tangent. Nominal offsets already
        # carry the individual track derivative, including any planned rotation.
        ta, tb = max(0., t_s-0.01), min(self.mission.duration_s, t_s+0.01)
        dyaw = self.mission.sample_center(tb)["yaw"] - self.mission.sample_center(ta)["yaw"]
        omega = math.remainder(dyaw, math.tau) / max(tb-ta, 1e-6)
        morphed: Dict[str, Dict[str, float]] = {}
        for bid, rf in raw_refs.items():
            o0x, o0y = self._shape_offset_enu(
                self.morph_prev_shape, bid, self.morph_prev_radius, center["yaw"], rf, center
            )
            o1x, o1y = self._shape_offset_enu(
                self.morph_target_shape, bid, self.morph_target_radius, center["yaw"], rf, center
            )
            ox = o0x + (o1x - o0x) * alpha
            oy = o0y + (o1y - o0y) * alpha
            def velocity(shape: str, scale: float, x: float, y: float) -> Tuple[float, float]:
                if shape == "nominal":
                    return (rf["vx"]-center["vx"])*scale, (rf["vy"]-center["vy"])*scale
                return -omega*y, omega*x
            v0 = velocity(self.morph_prev_shape, self.morph_prev_radius, o0x, o0y)
            v1 = velocity(self.morph_target_shape, self.morph_target_radius, o1x, o1y)
            vx = center["vx"] + (1-alpha)*v0[0] + alpha*v1[0] + alpha_dot*(o1x-o0x)
            vy = center["vy"] + (1-alpha)*v0[1] + alpha*v1[1] + alpha_dot*(o1y-o0y)
            morphed[bid] = {
                "t": t_s,
                "x": center["x"] + ox,
                "y": center["y"] + oy,
                "vx": vx,
                "vy": vy,
                "yaw": math.atan2(vy, vx) if vx or vy else center["yaw"],
                "speed": math.hypot(vx, vy),
            }
        return morphed

    # ------------------------------------------------------------------
    # 起航前自动体检 (Pre-flight Check) — 涵盖全部编队船及实船态 usv3
    # ------------------------------------------------------------------
    def participants(self):
        ids = list(self.mission.active_boats)
        if self.mission.intruder_track and "usv3" not in ids:
            ids.append("usv3")
        return ids

    def route_check(self, tracks, staging=False, states=None):
        return check_routes(tracks, self.geofence, self.mission.buoys,
                            states if states is not None else self.fleet.get_states(),
                            max(self.inter_usv_safe_dist_m, self.inter_usv_repulse_dist_m),
                            self.max_speed_mps, staging)

    def validate_plan(self, fresh=False):
        gf = self.geofence
        key = (self.mission.revision, gf.enabled, tuple(gf.safe_polygon), self.controller_mode)
        routes = self.mission.mission_mode == "routes"
        if self.controller_mode == "v6_online":
            key += (tuple(gf.raw_polygon), gf.margin_m, bool(self.mission.buoys))
        if routes:
            states = self.fleet.get_states()
            key += (self.max_speed_mps, self.inter_usv_safe_dist_m, self.inter_usv_repulse_dist_m,
                    tuple(gf.raw_polygon), tuple(tuple(sorted(b.items())) for b in self.mission.buoys),
                    tuple((bid, s.hull_radius_m) for bid, s in states.items()))
        if fresh or key != self._validation_key:
            if self.controller_mode == "v6_online":
                # Formation planning never samples the traffic execution track.
                pts = [(p["x"], p["y"]) for track in self.mission.boat_tracks.values() for p in track]
            else:
                pts = self.mission.get_transformed_envelope_points()
            val = gf.validate_points(pts)
            if not pts or any(not self.mission.boat_tracks.get(b) for b in self.mission.active_boats):
                val["valid"] = False
            if self.controller_mode == "v6_online":
                tf = self.mission.transform
                if (self.mission.mission_name not in SCENARIOS or tuple(self.mission.active_boats) != IDS
                        or self.mission.buoys or not gf.enabled or set(gf.raw_polygon) != set(OUTER)
                        or gf.margin_m != 0.5 or tf.length_scale != 1. or tf.radius_scale != 1.
                        or tf.rotation_deg or tf.offset_e_m or tf.offset_n_m or tf.time_scale != 1.
                        or tf.t_start_s or self.mission.duration_s != self.mission.raw_duration_s
                        or bool(self.mission.intruder_track) != (self.mission.mission_name != "v6_nominal")):
                    val["valid"] = False
            if routes:
                val["routes"] = self.route_check(self.mission.boat_tracks, states=states)
                val["valid"] = val["valid"] and val["routes"]["valid"]
            self._validation_key, self._validation = key, val
        return dict(self._validation)

    @staticmethod
    def navigation_issue(st, strict: bool = False):
        if not st or not st.connected:
            return "通信断链"
        fc_lim = 2.5 if strict else 4.0
        sens_lim = 2.0 if strict else 4.0
        if st.source_mode in ("real", "hitl"):
            if not st.fc_connected:
                return "飞控断开"
            if st.fc_age_s > fc_lim:
                return "飞控数据过期或需更新船端"
        if st.source_mode == "real":
            if st.gps_fix < 3 or st.gps_age_s > sens_lim:
                return "GPS 定位无效或过期"
            if st.heading_age_s > sens_lim:
                return "航向过期"
        if not all(math.isfinite(x) for x in (st.east_m, st.north_m, st.yaw_rad, st.battery_v)):
            return "遥测无效"
        return ""

    def fault(self, st, dt: float = 0.0, strict: bool = False):
        issue = self.navigation_issue(st, strict=strict)
        if issue:
            return issue
        # 2.4G 水面偶发单包排队抖动不应误触发全队急停（RTT 保留在 HUD/起航体检中告警；真实断链由 link_timeout + 船端看门狗兜底）
        if st.source_mode == "real" and st.battery_v <= 1:
            return "电压未知"
        if 1 < st.battery_v < self.low_battery_v and not (st.source_mode == "hitl" and st.battery_v < 7):
            # 极低电压(<9.2V)或起航前严格体检立即拦截；加速瞬时压降(9.2V~low_battery_v)连续 >=3.0s 才触发急停
            hard_floor = min(self.low_battery_v - 0.6, 9.2)
            if strict or dt <= 0.0 or st.battery_v < hard_floor:
                return f"低电量 {st.battery_v:.1f}V"
            self._low_bat_s[st.boat_id] = self._low_bat_s.get(st.boat_id, 0.0) + dt
            if self._low_bat_s[st.boat_id] >= 3.0:
                return f"低电量 {st.battery_v:.1f}V"
        elif st and st.boat_id:
            self._low_bat_s[st.boat_id] = 0.0
        return ""

    def readiness_issue(self, st):
        issue = self.fault(st, strict=True)
        if not issue and st.source_mode in ("real", "hitl") and st.rtt_ms > 600:
            return f"延迟过高 {st.rtt_ms:.0f}ms"
        if not issue and st.source_mode == "real" and self.geofence.enabled:
            if not self.geofence.check_point(st.east_m, st.north_m, use_safe=False)[0]:
                return "当前位置在围栏外，请核对标定和船位"
        return issue

    @staticmethod
    def guided(st):
        return st.armed and st.mode == "GUIDED" and 1750 <= st.rc_ch5 <= 2200 and 800 <= st.rc_ch6 <= 1250

    def _hold(self, ids):
        self._last_targets.clear()
        now = time.monotonic()
        for bid in dict.fromkeys(ids):
            seq = "" if self.fleet.is_sim() else self.fleet.next_command_id()
            self._hold_requests[bid] = dict(seq=seq, since=now, sent=now, attempts=1, status="pending")
            self.fleet.send_hold(bid, seq)

    def _check_holds(self, states):
        now = time.monotonic()
        for bid, req in self._hold_requests.items():
            if req.get("status") == "confirmed":
                continue
            st = states.get(bid)
            if not st or not st.connected:
                req["status"] = "offline"
            elif st.source_mode in ("sim", "virtual"):
                req["status"] = "simulated"
            elif (st.fc_connected and st.fc_age_s <= 2.5
                  and (st.fc_mode == "HOLD" or not st.armed)
                  and st.hold_ack == req["seq"]):
                req["status"] = "confirmed"
            elif not st.armed and self.state == "IDLE":
                req["status"] = "confirmed"
            elif now - req["since"] >= 3:
                req["status"] = "timeout"
            else:
                req["status"] = "pending"
            if (req["status"] == "pending" and req["attempts"] < 5
                    and now - req["sent"] >= 0.4 and st.mode == "GUIDED"):
                self.fleet.send_hold(bid, req["seq"])
                req.update(sent=now, attempts=req["attempts"] + 1)

    def _release_holds(self):
        self._hold_requests.clear()
        self._last_targets.clear()

    def get_preflight_check(self) -> Dict[str, Any]:
        states = self.fleet.get_states()
        with self._lock:
            active = self.participants()
            boat_checks = []
            all_ok = True
            headings = []
            for bid in active:
                st = states.get(bid)
                if not st:
                    all_ok = False
                    continue
                issue = self.readiness_issue(st)
                link_s = "ok" if st.connected else "fail"
                rtt_s = "fail" if not st.connected else ("ok" if st.rtt_ms <= 250 else ("warn" if st.rtt_ms <= 600 else "fail"))
                gps_s = "fail" if self.navigation_issue(st) else "ok"
                usb_hitl_power = (st.source_mode == "hitl" and st.battery_v < 7.0)
                bat_s = (
                    "warn"
                    if (st.battery_v <= 1.0 or usb_hitl_power)
                    else ("ok" if st.battery_v >= self.low_battery_v + 0.6 else ("warn" if st.battery_v >= self.low_battery_v else "fail"))
                )
                rc_s = "ok" if self.guided(st) else "warn"
                if st.connected:
                    headings.append(st.heading_deg)
                if issue or rc_s != "ok":
                    all_ok = False
                boat_checks.append(
                    {
                        "boat_id": bid,
                        "label": st.boat_label,
                        "issue": issue,
                        "role": st.role,
                        "source_mode": st.source_mode,
                        "link": link_s,
                        "rtt_ms": st.rtt_ms,
                        "rtt": rtt_s,
                        "loss_pct": st.packet_loss_pct,
                        "gps_fix": st.gps_fix,
                        "satellites": st.satellites,
                        "hdop": st.hdop,
                        "gps": gps_s,
                        "battery_v": st.battery_v,
                        "battery": bat_s,
                        "mode": st.mode,
                        "armed": st.armed,
                        "rc": rc_s,
                    }
                )

            # 罗盘航向一致性（最大夹角差）
            compass_spread = 0.0
            for i in range(len(headings)):
                for j in range(i + 1, len(headings)):
                    compass_spread = max(compass_spread, abs(wrap_angle_deg(headings[i] - headings[j])))
            compass_s = "ok" if compass_spread <= 45.0 else ("warn" if compass_spread <= 90.0 else "fail")

            # 电子围栏检查
            gf_val = self.validate_plan()
            if not self.geofence.enabled:
                gf_s = "fail" if self.fleet.run_mode() == "real" else "warn"
                all_ok = all_ok and gf_s != "fail"
                gf_note = "未启用电子围栏（建议室外先单船跑圈建围栏）"
            elif gf_val["valid"]:
                gf_s = "ok"
                gf_note = f"轨迹中心线最小余量 {gf_val['min_clearance_m']} m"
                if self.fleet.run_mode() == "real" and self.geofence.source.startswith("yaml:"):
                    gf_s = "warn"
                    gf_note += " · 当前为模板围栏，请复核现场标定"
            else:
                gf_s = "fail"
                gf_note = gf_val.get("routes", {}).get("message") or f"有 {gf_val['num_outside']} 个轨迹点越界"
                all_ok = False

            return {
                "ready": all_ok and bool(active) and not self.geofence.teaching and gf_val["valid"],
                "boats": boat_checks,
                "compass_spread_deg": round(compass_spread, 1),
                "compass": compass_s,
                "geofence": gf_s,
                "geofence_note": gf_note,
                "fault_policy": self.fault_policy,
            }

    # ------------------------------------------------------------------
    # 任务控制指令（实船强制校验 GPS Fix >= 3 及实船态 usv3 就绪）
    # ------------------------------------------------------------------
    def _check_active_boats_ready(self, check_plan=True) -> Tuple[bool, str]:
        states = self.fleet.get_states()
        if self.geofence.teaching or not self.participants():
            return False, "请先结束围栏示教并选择出航船只"
        if not self.geofence.enabled and self.fleet.run_mode() == "real":
            return False, "实船需要启用电子围栏"
        for bid in self.participants():
            st = states.get(bid)
            issue = self.readiness_issue(st)
            if issue:
                return False, f"{bid} · {issue}"
            if not self.guided(st):
                return False, f"{bid} · 请确认 GUIDED、解锁及遥控档位"
        if check_plan:
            result = self.validate_plan(fresh=True)
            if not result["valid"]:
                return False, result.get("routes", {}).get("message") or "轨迹缺失或越出安全围栏，请先检查任务"
        return True, "OK"

    def stage_mission(self, auto_start: bool = False) -> Tuple[bool, str]:
        with self._lock:
            if self.state not in ("IDLE", "COMPLETED", "STAGED"):
                return False, "请先停止当前任务"
            ok, reason = self._check_active_boats_ready()
            if not ok:
                self._log_event("warn", f"无法集结: {reason}")
                return False, reason
            if self.mission.mission_mode == "routes":
                check = self.route_check(self.mission.boat_tracks, staging=True)
                if not check["valid"]:
                    return False, "无法集结 · " + check["message"]
            self._release_holds()
            self.paused_from = ""
            self._staging_arrived.clear()
            self.metrics["staging_ready"] = False
            self.sim_time_s = 0.0
            self.degraded_boats.clear()
            self._reset_morph()
            self.v6_engine.reset()
            self._v6_revision = self.mission.revision
            self.auto_start_after_staging = bool(auto_start)
            self.state = "STAGING"
            self._run_min_inter_usv_m = 999.0
            self._run_min_obstacle_clearance_m = 999.0
            self._run_min_wall_clearance_m = 999.0
            self._run_err_sq_sum = 0.0
            self._gf_breach_s.clear()
            self._low_bat_s.clear()
            self._run_err_count = 0
            self._log_event(
                "info",
                "进入集结状态 (STAGING)，各船正前往 t=0 编队起始点",
                voice_key="stage",
                voice_text="开始集结，各船前往编队起始点",
            )
            return True, self.status_message

    def start_mission(self, auto_record: bool = True) -> Tuple[bool, str]:
        with self._lock:
            if self.state not in ("IDLE", "COMPLETED", "STAGED", "PAUSED", "PAUSED_BY_RC"):
                return False, "当前状态不能启动，请先停止或完成集结"
            resume = self.state in ("PAUSED", "PAUSED_BY_RC")
            ok, reason = self._check_active_boats_ready(check_plan=not (resume and self.paused_from == "RETURNING"))
            if not ok:
                self._log_event("warn", f"无法启动任务: {reason}")
                return False, reason
            if self.mission.mission_mode == "routes" and resume and self.paused_from == "RUNNING":
                targets = self.mission.sample_boats(self.sim_time_s)
                states = self.fleet.get_states()
                if any(math.hypot(states[b].east_m-p["x"], states[b].north_m-p["y"]) > self.staging_tol_m
                       for b, p in targets.items()):
                    return False, "已偏离暂停位置，请停止并重新集结"
                check = self.route_check({b: [p] for b, p in targets.items()}, staging=True, states=states)
                if not check["valid"]:
                    return False, "继续前检查 · " + check["message"]
            if self.mission.mission_mode == "routes" and (not resume or self.paused_from == "STAGING"):
                check = self.route_check(self.mission.boat_tracks, staging=True)
                if not check["valid"]:
                    return False, "起点检查 · " + check["message"]
            if self.state == "STAGED" or (self.mission.mission_mode == "routes" and not resume):
                states = self.fleet.get_states()
                if any(math.hypot(states[b].east_m - p["x"], states[b].north_m - p["y"]) > self.staging_tol_m
                       for b, p in self._start_slots().items()):
                    return False, "已有船只偏离起点，请重新集结"
            if self.controller_mode == "v6_online" and resume and self.paused_from == "RUNNING":
                states = self.fleet.get_states()
                m = self.v6_engine.motion
                offsets = geometry(m.theta, self.v6_engine.limits.variant)[0]
                if any(math.hypot(states[b].east_m-m.x-x, states[b].north_m-m.y-y) > self.v6_engine.limits.E
                       or abs(states[b].yaw_rad) > 1.25 for b, (x, y) in zip(IDS, offsets)):
                    return False, "v6 暂停后已偏离跟踪范围，请停止并重新集结"
            if self.controller_mode == "v6_online" and not resume:
                if not self.v6_engine.captured(self.fleet.get_states(), self._start_slots()):
                    return False, "v6 起点捕获失败，请检查槽位、船速、航向和遥测时效"
            if (auto_record and self.recorder and not self.recorder.is_recording
                    and not (resume and self.paused_from in ("STAGING", "RETURNING"))):
                try:
                    self.recorder.start(self.mission.get_summary(), self.geofence.to_dict())
                except (ValueError, TypeError, OSError) as exc:
                    return False, f"记录器启动失败，已取消启动 · {exc}"
            self._release_holds()
            if resume and self.paused_from in ("STAGING", "RETURNING"):
                self.state = self.paused_from
                self.paused_from = ""
                self._dock_arrived.clear()
                self._staging_arrived.clear()
                self._log_event("info", "继续集结" if self.state == "STAGING" else "继续返航")
                return True, self.status_message
            if not resume:
                self.sim_time_s = 0.0
                self.degraded_boats.clear()
                self._reset_morph()
                self.v4_engine.reset()
                self.v6_engine.reset()
                self._v6_revision = self.mission.revision
                self._run_min_inter_usv_m = 999.0
                self._run_min_obstacle_clearance_m = 999.0
                self._run_min_wall_clearance_m = 999.0
                self._run_err_sq_sum = 0.0
                self._gf_breach_s.clear()
                self._low_bat_s.clear()
                self._run_err_count = 0
                self.clear_trails()
                if self.controller_mode != "v6_online" and self.fleet.is_sim() and self.state != "STAGED" and self.mission.intruder_track:
                    p0 = self.mission.intruder_track[0]
                    self.fleet.sim_teleport({"usv3": (p0["x"], p0["y"], p0["yaw"])})
            self.state = "RUNNING"
            self.last_step_wall = time.time()
            self._log_event(
                "info",
                f"开始执行任务: {self.mission.mission_name} ({self.mission.mission_mode})",
                voice_key="start",
                voice_text="编队任务已启动",
            )
            return True, self.status_message

    def _start_slots(self):
        slots = self.mission.get_start_positions()
        if self.mission.intruder_track:
            slots["usv3"] = self.mission.intruder_track[0]
        return slots

    def pause_mission(self, by_rc=False, detail: str = "") -> Tuple[bool, str]:
        with self._lock:
            if self.state not in ("RUNNING", "STAGING", "RETURNING"):
                return False, "当前没有可暂停的航行"
            self.paused_from = self.state
            self.v6_engine.recovery_since = None
            self.v6_engine.previous_courses.clear()
            self.state = "PAUSED_BY_RC" if by_rc else "PAUSED"
            self.auto_start_after_staging = False
            self._hold(self.dock_slots or self.participants())
            rc_msg = f"遥控/船端暂停，需手动继续 ({detail})" if detail else "遥控接管，需手动继续"
            self._log_event("warn", rc_msg if by_rc else "任务暂停，已请求停船", "pause", "任务已暂停")
            return True, self.status_message

    def stop_mission(self) -> Tuple[bool, str]:
        with self._lock:
            self.state = "IDLE"
            self.sim_time_s = 0.0
            self.degraded_boats.clear()
            self._reset_morph()
            self.v4_engine.reset()
            self.v6_engine.reset()
            self.metrics["v6_online"] = {}
            self.auto_start_after_staging = False
            self._hold(self.dock_slots or self.participants())
            self.paused_from = ""
            self.metrics["staging_ready"] = False
            self.dock_slots.clear()
            self._dock_arrived.clear()
            self._staging_arrived.clear()
            if self.recorder and self.recorder.is_recording:
                self.recorder.stop()
            self._log_event("info", "任务已停止，已请求 HOLD")
            return True, self.status_message

    def emergency_hold(self, reason: str = "上位机一键急停") -> Tuple[bool, str]:
        with self._lock:
            if self.controller_mode == "v6_online":
                self.v6_engine.telemetry["status"] = "ABORTED"
                self.metrics["v6_online"] = dict(self.v6_engine.telemetry)
            self.state = "EMERGENCY_HOLD"
            self.auto_start_after_staging = False
            self.dock_slots.clear()
            self._dock_arrived.clear()
            self._staging_arrived.clear()
            self._hold(self.cfg.get("fleet", {}))
            self.metrics["staging_ready"] = False
            if self.recorder and self.recorder.is_recording:
                self.recorder.stop()
            self._log_event("error", f"已请求全队急停，请核对回执 · {reason}", voice_key="ehalt", voice_text="警告，触发紧急停船")
            return True, self.status_message

    def return_to_dock(self, dock_e: float = 0.0, dock_n: float = 0.0, spacing_m: float = 3.2) -> Tuple[bool, str]:
        """按安全区长轴分配泊位，沿轴排序减少交叉。"""
        with self._lock:
            if self.state in ("EMERGENCY_HOLD", "RETURNING"):
                return False, "请先确认当前任务状态"
            ok, reason = self._check_active_boats_ready(check_plan=False)
            if not ok:
                return False, reason
            if not all(map(math.isfinite, (dock_e, dock_n, spacing_m))) or spacing_m <= 0:
                return False, "返航参数无效"
            states = self.fleet.get_states()
            ids = self.participants()
            poly = self.geofence.safe_polygon if self.geofence.enabled else []
            ux, uy = 1.0, 0.0
            if poly:
                if dock_e == dock_n == 0:
                    dock_e, dock_n = polygon_centroid(poly)
                edges = [(b[0]-a[0], b[1]-a[1]) for a, b in zip(poly, poly[1:]+poly[:1])]
                dx, dy = max(edges, key=lambda v: math.hypot(*v))
                length = math.hypot(dx, dy)
                ux, uy = dx/length, dy/length
            ids.sort(key=lambda bid: states[bid].east_m * ux + states[bid].north_m * uy)
            # 到位容差 0.45 m，两个泊位需同时容纳两船各自的误差。
            minimum = max(self.inter_usv_safe_dist_m, 2 * max(states[b].hull_radius_m for b in ids)) + 0.9
            spacing = max(minimum, spacing_m)
            while True:
                slots = {}
                for i, bid in enumerate(ids):
                    offset = (i - (len(ids)-1)/2) * spacing
                    slots[bid] = (dock_e + ux * offset, dock_n + uy * offset)
                if all(self.geofence.check_point(*p, use_safe=True)[1] >= 0.45 for p in slots.values()):
                    break
                if spacing <= minimum or not poly:
                    return False, "安全区不足以布置返航点，未执行返航"
                spacing = max(minimum, min(spacing * 0.9, length))
            self._release_holds()
            self.dock_slots = slots
            self._dock_arrived.clear()
            self.degraded_boats.clear()
            self._gf_breach_s.clear()
            self.auto_start_after_staging = False
            self.state = "RETURNING"
            self._log_event("info", "返航中 · " + "、".join(ids), "rtd", "开始返航")
            return True, self.status_message

    # ------------------------------------------------------------------
    # 主控制循环（同时支持 step_sync 供离线快速评测）
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        dt = 1.0 / max(2.0, self.control_hz)
        while not self._stop_evt.is_set():
            t0 = time.time()
            try:
                self._step(dt, use_fixed_dt=False)
            except Exception as exc:
                if self.state in ("STAGING", "RUNNING", "RETURNING"):
                    self.emergency_hold(f"控制循环异常: {exc}")
                else:
                    self._log_event("error", f"控制循环异常: {exc}")
            el = time.time() - t0
            if el < dt:
                time.sleep(dt - el)

    def step_sync(self, dt: float) -> None:
        """确定性固定步长执行一次控制迭代（供无头批量评测使用）。"""
        self._step(dt, use_fixed_dt=True)

    def _step(self, dt: float, use_fixed_dt: bool = False) -> None:
        with self._lock:
            states = self.fleet.get_states()
            now = time.time()
            self._check_holds(states)
            for bid, st in states.items():
                if not st.connected:
                    continue
                dq = self.live_trails.get(bid)
                if dq is not None:
                    if not dq or math.hypot(st.east_m - dq[-1][0], st.north_m - dq[-1][1]) >= 0.15:
                        dq.append([round(st.east_m, 2), round(st.north_m, 2)])
            if self.geofence.teaching:
                t_st = states.get(self.geofence.teaching_boat_id)
                if not self.navigation_issue(t_st):
                    self.geofence.add_teaching_sample(t_st.east_m, t_st.north_m)

            active_boats = list(self.mission.active_boats)
            rc_interrupted = []
            fault_boats = []
            geofence_breached = []

            monitored = list(self.dock_slots) if self.state == "RETURNING" else self.participants()
            moving = self.state in ("STAGING", "RUNNING", "RETURNING")
            for bid in monitored if moving else ():
                st = states.get(bid)
                if bid in self.degraded_boats:
                    continue
                issue = self.fault(st, dt=dt, strict=False)
                if issue:
                    fault_boats.append((bid, issue))
                    continue
                if bid in self._dock_arrived:
                    req = self._hold_requests.get(bid, {})
                    if req.get("status") == "timeout":
                        fault_boats.append((bid, "泊位停船未确认"))
                    elif st.mode not in ("GUIDED", "HOLD"):
                        rc_interrupted.append(bid)
                elif not self.guided(st):
                    rc_interrupted.append(bid)

                if self.geofence.enabled and st.connected:
                    ok_raw, dist_raw = self.geofence.check_point(st.east_m, st.north_m, use_safe=False)
                    # 抗 GPS 漂移去抖电子围栏策略:
                    # 实船集结同样监控越界，仿真允许从围栏外复位。
                    # - RUNNING(运行)阶段单帧 GPS 飘移 0.5~1.2m 仅靠软拉回纠正；
                    #   仅当连续 >= 1.5s 越出 > 1.2m 或瞬间冲出 > 3.5m 时触发硬急停！
                    if (self.state in ("RUNNING", "RETURNING") or st.source_mode == "real") and not ok_raw:
                        if dist_raw < -3.5:
                            geofence_breached.append((bid, dist_raw))
                        elif dist_raw < -1.2:
                            self._gf_breach_s[bid] = self._gf_breach_s.get(bid, 0.0) + dt
                            if self._gf_breach_s[bid] >= 1.5:
                                geofence_breached.append((bid, dist_raw))
                        else:
                            self._gf_breach_s[bid] = max(0.0, self._gf_breach_s.get(bid, 0.0) - dt * 0.5)
                    else:
                        self._gf_breach_s[bid] = 0.0

            if moving:
                if self.mission.mission_mode == "routes" and self.state in ("STAGING", "RUNNING"):
                    for i, a in enumerate(monitored):
                        for b in monitored[i+1:]:
                            pa, pb = states.get(a), states.get(b)
                            if not pa or not pb or not pa.connected or not pb.connected:
                                continue
                            limit = max(self.inter_usv_safe_dist_m, pa.hull_radius_m + pb.hull_radius_m)
                            if math.hypot(pa.east_m-pb.east_m, pa.north_m-pb.north_m) < limit:
                                self.emergency_hold(f"{a} 和 {b} 实时间距低于 {limit:.2f} m")
                                return
                if geofence_breached and self.geofence_enforce_hold:
                    b_str = ", ".join(f"{b}({d:.1f}m)" for b, d in geofence_breached)
                    self.emergency_hold(f"船只越出电子围栏边界: {b_str}")
                    self._update_metrics(states, {})
                    return

                # 处理失联/低电分级容错策略
                if fault_boats:
                    f_str = ", ".join(f"{b}:{r}" for b, r in fault_boats)
                    if (self.controller_mode != "v6_online" and self.mission.mission_mode != "routes" and self.state == "RUNNING" and self.fault_policy == "single_hold_degrade"
                            and set(active_boats) - self.degraded_boats - {b for b, _ in fault_boats}):
                        for fb, fr in fault_boats:
                            self.degraded_boats.add(fb)
                            self._hold([fb])
                        self._log_event(
                            "warn",
                            f"单船故障降级隔离 ({f_str}) -> 已请求故障船 HOLD，其余船降级运行",
                            voice_key="degrade",
                            voice_text="检测到单船故障，已切换降级模式，其余船继续执行",
                        )
                    else:
                        self.emergency_hold(f"船只故障触发全队急停: {f_str}")
                        self._update_metrics(states, {})
                        return

                if rc_interrupted:
                    parts = []
                    for bid in rc_interrupted:
                        s = states.get(bid)
                        if s:
                            parts.append(f"{bid}:{s.mode}/arm={int(s.armed)}/ch5={s.rc_ch5}/ch6={s.rc_ch6}")
                        else:
                            parts.append(bid)
                    self.pause_mission(by_rc=True, detail=", ".join(parts))
                    self._update_metrics(states, {})
                    return

            healthy_boats = [b for b in active_boats if b not in self.degraded_boats]
            refs: Dict[str, Dict[str, float]] = {}

            if self.state == "STAGING":
                refs = self._start_slots()
                errors = {bid: math.hypot(ref["x"] - states[bid].east_m, ref["y"] - states[bid].north_m)
                          for bid, ref in refs.items()}
                max_err = max(errors.values())
                self.metrics["staging_max_err_m"] = round(max_err, 2)
                self.metrics["staging_ready"] = max_err <= self.staging_tol_m
                v6 = self.controller_mode == "v6_online"
                if v6:
                    if self.mission.revision != self._v6_revision or not self.validate_plan()["valid"]:
                        self.emergency_hold("v6 集结计划已改变")
                        return
                    self.metrics["staging_ready"] = self.v6_engine.captured(states, refs)
                if not self.metrics["staging_ready"]:
                    for bid, ref in refs.items():
                        st = states[bid]
                        err = errors[bid]
                        # 集结到位迟滞：进入 <=0.35m 后下发 speed=0.0（船端转零速停桨，不再绕起点打转），
                        # 仅当被风吹偏 >0.50m 时重新逼近起点。
                        if v6:
                            if err <= min(self.v6_engine.limits.E, 0.20):
                                self._staging_arrived.add(bid)
                            else:
                                self._staging_arrived.discard(bid)
                        elif bid in self._staging_arrived:
                            if err > 0.50:
                                self._staging_arrived.discard(bid)
                        elif err <= 0.35:
                            self._staging_arrived.add(bid)

                        if bid in self._staging_arrived:
                            self.fleet.send_goto(bid, st.east_m, st.north_m, 0.0, ref["yaw"])
                        else:
                            self._drive_boat(bid, st, ref, states,
                                             max_speed=self.staging_speed_mps,
                                             feedforward=False, avoid_intruder=False)
                elif self.auto_start_after_staging:
                    self._staging_arrived.clear()
                    self.auto_start_after_staging = False
                    if self.mission.mission_mode == "routes":
                        ok, reason = self._check_active_boats_ready()
                        check = self.route_check(self.mission.boat_tracks, staging=True, states=states)
                        if not ok or not check["valid"]:
                            self.emergency_hold("集结后复核失败 · " + (reason if not ok else check["message"]))
                            return
                    self.state = "RUNNING"
                    self.last_step_wall = now
                    if self.recorder and not self.recorder.is_recording:
                        self.recorder.start(self.mission.get_summary(), self.geofence.to_dict())
                    self._log_event("info", f"{len(refs)} 船集结完成，开始任务", "stage_ok", "集结完成，开始任务")
                else:
                    self._staging_arrived.clear()
                    self.state = "STAGED"
                    self._hold(refs)
                    self._log_event("info", "集结完成 · 确认程序档后手动启动")

            elif self.state == "RETURNING":
                all_arrived = True
                for bid, (de, dn) in self.dock_slots.items():
                    st = states[bid]
                    dist = math.hypot(de - st.east_m, dn - st.north_m)
                    if bid in self._dock_arrived:
                        if dist > 0.45:
                            self.emergency_hold(f"{bid} 偏离返航泊位")
                            return
                        if self._hold_requests[bid]["status"] not in ("confirmed", "simulated"):
                            all_arrived = False
                    elif dist <= 0.45:
                        all_arrived = False
                        self._dock_arrived.add(bid)
                        self._hold([bid])
                    else:
                        all_arrived = False
                        ref_dock = {"t": 0.0, "x": de, "y": dn, "vx": 0.0, "vy": 0.0, "yaw": st.yaw_rad, "speed": 0.0}
                        self._drive_boat(
                            bid, st, ref_dock, states,
                            max_speed=self.staging_speed_mps,
                            feedforward=False,
                            avoid_intruder=False,
                        )
                if all_arrived:
                    self.state = "IDLE"
                    self.dock_slots.clear()
                    self._dock_arrived.clear()
                    if self.recorder and self.recorder.is_recording:
                        self.recorder.stop()
                    self._log_event(
                        "info",
                        "参与船已到位，HOLD 或上锁已确认",
                        voice_key="rtd_done",
                        voice_text="参与船已到达泊位，请核对船体状态",
                    )

            elif self.state == "RUNNING":
                step_dt = dt if use_fixed_dt else (clamp(now - self.last_step_wall, 0.0, 0.25) if self.last_step_wall > 0 else dt)
                self.last_step_wall = now
                self.sim_time_s += step_dt

                if self.controller_mode == "v6_online":
                    refs = self._run_v6(states, step_dt)
                elif self.sim_time_s >= self.mission.duration_s:
                    self.sim_time_s = self.mission.duration_s
                    self.state = "COMPLETED"
                    self._hold(self.participants())
                    if self.recorder and self.recorder.is_recording:
                        self.recorder.stop()
                    self._log_event(
                        "info",
                        f"任务完成！总时长 {self.mission.duration_s:.1f}s",
                        voice_key="done",
                        voice_text="编队任务已完成，已请求停船",
                    )
                else:
                    raw_refs = self.mission.sample_boats(self.sim_time_s)
                    refs = self._apply_morph_refs(raw_refs, self.sim_time_s)
                    # 曲线前瞻参考点 (沿真实轨迹弧线采样，减少急弯切角与滞后)
                    look_dt = min(self.lookahead_s * 0.55, max(0.0, self.mission.duration_s - self.sim_time_s))
                    ahead_refs = (
                        self._apply_morph_refs(self.mission.sample_boats(self.sim_time_s + look_dt), self.sim_time_s + look_dt)
                        if look_dt > 0.05
                        else refs
                    )
                    if self.controller_mode in ("v4_a1_drift", "v4_online") and self.mission.mission_mode == "formation":
                        self.v4_engine.estimator.enable_shear = (self.controller_mode == "v4_online")
                        nom_edge_now = max(
                            1.2,
                            self.mission.nominal_edge_length_m
                            * self.mission.transform.radius_scale
                            * self.morph_target_radius,
                        )
                        eff_inter_rep = min(
                            self.inter_usv_repulse_dist_m,
                            max(0.38 * 2.4 + 0.35, nom_edge_now * 0.68),
                        )
                        eff_inter_safe = min(
                            self.inter_usv_safe_dist_m,
                            max(0.38 * 2.2 + 0.12, eff_inter_rep - 0.35),
                        )

                        if self._v4_track_revision != self.mission.revision:
                            self._v4_track_at.cache_clear()
                            self._v4_track_revision = self.mission.revision
                        horizon_refs: Dict[float, Dict[str, Dict[str, float]]] = {}

                        def _sample_ref_single(bid_q: str, t_q: float) -> Dict[str, float]:
                            if t_q not in horizon_refs:
                                # Fixed-step horizons overlap up to roundoff.
                                raw = self._v4_track_at(round(t_q, 9))
                                horizon_refs[t_q] = self._apply_morph_refs(raw, t_q)
                            return horizon_refs[t_q].get(bid_q, refs[bid_q])

                        is_preplanned = (
                            self.mission.has_preplanned_avoidance
                            and self.mission.transform.tracking_mode == "preplanned_track"
                        )
                        v4_cmds = self.v4_engine.step_fleet(
                            dt=step_dt,
                            sim_time_s=self.sim_time_s,
                            healthy_boats=healthy_boats,
                            states=states,
                            refs=refs,
                            sample_ref_fn=_sample_ref_single,
                            duration_s=self.mission.duration_s,
                            geofence=self.geofence,
                            buoys=self.mission.buoys,
                            kp_pos=self.kp_pos,
                            max_speed=self.max_speed_mps,
                            inter_safe_d=eff_inter_safe,
                            intr_margin=(0.12 if is_preplanned else self.intruder_safe_margin_m),
                            starboard_bias=self.colregs_starboard_bias,
                            avoid_intruder=(bool(self.mission.intruder_track) and not is_preplanned),
                        )
                        for bid in healthy_boats:
                            st = states.get(bid)
                            ref = refs.get(bid)
                            cmd = v4_cmds.get(bid)
                            if not st or not ref or cmd is None:
                                continue
                            vx_app, vy_app, ox, oy = cmd
                            self._dispatch_velocity_target(
                                bid,
                                st,
                                ref,
                                vx_app,
                                vy_app,
                                max_speed=self.max_speed_mps,
                                ahead_ref=ahead_refs.get(bid),
                                feedforward=True,
                                allow_ahead_blend=(
                                    math.hypot(ox, oy) < 0.08
                                    and not self.v4_engine.safety_filter.has_correction(bid)
                                ),
                            )
                    else:
                        for bid in healthy_boats:
                            st = states.get(bid)
                            ref = refs.get(bid)
                            if not st or not ref:
                                continue
                            self._drive_boat(
                                bid, st, ref, states,
                                max_speed=self.max_speed_mps,
                                feedforward=True,
                                avoid_intruder=(self.mission.mission_mode == "formation"),
                                ahead_ref=ahead_refs.get(bid),
                            )
                        # Shadow-mode Pillar-1 observability logging during classic baseline runs (zero control effect!)
                        if self.mission.mission_mode == "formation":
                            self.v4_engine.estimator.enable_shear = True
                            self.v4_engine.shadow_update(step_dt, healthy_boats, states, self._last_dispatched_vel)
                    # 入侵船 usv3 升级为闭环前馈 + 位置反馈 + 曲线前瞻跟踪，精准卡点时空交汇
                    intr_ref = self.mission.sample_intruder(self.sim_time_s)
                    if intr_ref and "usv3" in states and "usv3" not in self.degraded_boats:
                        st3 = states["usv3"]
                        if st3.connected and st3.armed and st3.mode == "GUIDED":
                            intr_ahead = self.mission.sample_intruder(min(self.mission.duration_s, self.sim_time_s + look_dt))
                            self._drive_intruder(st3, intr_ref, intr_ahead)

            self._update_metrics(states, refs)
            if (
                self.state == "RUNNING"
                and self.metrics["min_intruder_clearance_m"] < 6.5
            ):
                self._log_event(
                    "warn",
                    f"动态入侵船接近 (净空 {self.metrics['min_intruder_clearance_m']:.1f}m)，避障生效中",
                    voice_key="intruder_near",
                    voice_text="注意，动态入侵船接近，正在自动避让",
                )
            if self.recorder and self.recorder.is_recording:
                self.recorder.record_tick(
                    self.sim_time_s, self.state, states, refs, self.metrics,
                    use_sim_time=use_fixed_dt and (self.state == "RUNNING" or self.controller_mode == "v6_online"),
                )
                if self.controller_mode == "v6_online" and self.state in ("COMPLETED", "TIMEOUT", "UNRECOVERED", "ABORTED"):
                    self.recorder.stop()

    def _run_v6(self, states: Dict[str, BoatState], dt: float) -> Dict[str, Dict[str, float]]:
        if self.mission.revision != self._v6_revision or not self.validate_plan()["valid"]:
            self.emergency_hold("v6 任务或围栏已改变")
            return {}
        observed = {b: states[b] for b in self.participants()}
        decision = self.v6_engine.step(observed, self.sim_time_s, dt, self.mission.duration_s+8.,
                                       self.max_speed_mps)
        self.metrics["v6_online"] = dict(self.v6_engine.telemetry)
        if decision.status != "RUNNING":
            self.state = decision.status
            self._hold(observed)
            self._log_event("info" if self.state == "COMPLETED" else "error", f"v6 {self.state} · HOLD")
            return decision.refs
        for bid, (vx, vy) in decision.commands.items():
            self._dispatch_velocity_target(bid, states[bid], decision.refs[bid], vx, vy,
                                           max_speed=min(self.max_speed_mps, 1.15), allow_ahead_blend=False)
        # Separate boat-2 driver. Its reference never enters the governor.
        if "usv3" in observed:
            ref = self.mission.sample_intruder(self.sim_time_s)
            if ref:
                self._drive_intruder(observed["usv3"], ref)
        return decision.refs

    def _drive_intruder(
        self,
        st3: BoatState,
        intr_ref: Dict[str, float],
        intr_ahead: Optional[Dict[str, float]] = None,
    ) -> None:
        """动态入侵船 usv3 闭环前馈 + 位置反馈 + 曲线前瞻跟踪，精准卡点时空交汇。"""
        ex = intr_ref["x"] - st3.east_m
        ey = intr_ref["y"] - st3.north_m
        vx = intr_ref["vx"] + self.kp_pos * ex
        vy = intr_ref["vy"] + self.kp_pos * ey
        spd = math.hypot(vx, vy)
        max_spd = max(self.max_speed_mps, intr_ref["speed"] * 1.45)
        if spd > max_spd:
            sc = max_spd / spd
            vx *= sc
            vy *= sc
            spd = max_spd
        if self.controller_mode == "v6_online" or self.mission.mission_name in SCENARIOS:
            # Stop waiting segments at the present pose. Never chase a waypoint
            # behind the bow after braking or overshooting the final sample.
            if intr_ref["speed"] < 0.01 or vx*intr_ref["vx"]+vy*intr_ref["vy"] <= 0:
                vx = vy = 0.
            elif spd < 0.2:
                vx, vy = vx*0.2/spd, vy*0.2/spd
            self._dispatch_velocity_target("usv3", st3, intr_ref, vx, vy, min(self.max_speed_mps, 1.15),
                                           allow_ahead_blend=False)
            return
        look_t = self.lookahead_s
        if intr_ahead is not None:
            tx = 0.55 * (st3.east_m + vx * look_t) + 0.45 * intr_ahead["x"]
            ty = 0.55 * (st3.north_m + vy * look_t) + 0.45 * intr_ahead["y"]
        else:
            tx = st3.east_m + vx * look_t
            ty = st3.north_m + vy * look_t
        if self.geofence.enabled and len(self.geofence.safe_polygon) >= 3:
            ok_t, dist_t = self.geofence.check_point(tx, ty, use_safe=True)
            if not ok_t:
                cx, cy = polygon_centroid(self.geofence.safe_polygon)
                px, py = cx - st3.east_m, cy - st3.north_m
                pn = max(1e-3, math.hypot(px, py))
                blend = clamp((-dist_t) / 2.0, 0.25, 0.9)
                tx = tx * (1.0 - blend) + (st3.east_m + px / pn * 1.5) * blend
                ty = ty * (1.0 - blend) + (st3.north_m + py / pn * 1.5) * blend
        tx, ty = self.geofence.constrain_target(tx, ty)
        yaw_cmd = math.atan2(ty - st3.north_m, tx - st3.east_m) if spd > 0.08 else intr_ref["yaw"]
        self._last_targets["usv3"] = (round(tx, 2), round(ty, 2))
        # 等待段不强制最低航速。近点降低增益，避免把定位噪声当成推进需求。
        if intr_ref["speed"] < 0.01:
            spd = min(spd, max(0.0, math.hypot(ex, ey) - 0.08) * 0.6)
            yaw_cmd = st3.yaw_rad
        self.fleet.send_goto("usv3", tx, ty, min(spd, self.max_speed_mps), yaw_cmd)

    def _dispatch_velocity_target(
        self,
        bid: str,
        st: BoatState,
        ref: Dict[str, float],
        vx: float,
        vy: float,
        max_speed: float,
        ahead_ref: Optional[Dict[str, float]] = None,
        feedforward: bool = True,
        allow_ahead_blend: bool = True,
    ) -> None:
        """Convert desired ENU velocity vector into geofence-safe ArduRover GUIDED lookahead target."""
        ex = ref["x"] - st.east_m
        ey = ref["y"] - st.north_m
        spd = math.hypot(vx, vy)
        if spd > max_speed and spd > 1e-9:
            scale = max_speed / spd
            vx *= scale
            vy *= scale
            spd = max_speed

        look_t = self.lookahead_s
        target_e = st.east_m + vx * look_t
        target_n = st.north_m + vy * look_t
        if ahead_ref is not None and feedforward and allow_ahead_blend:
            target_e = 0.62 * target_e + 0.38 * (ahead_ref["x"] + 0.35 * ex)
            target_n = 0.62 * target_n + 0.38 * (ahead_ref["y"] + 0.35 * ey)

        if spd > 0.05:
            de = target_e - st.east_m
            dn = target_n - st.north_m
            ld = math.hypot(de, dn)
            if ld > 1e-4:
                clamped_ld = clamp(ld, 0.75, 1.05)
                if clamped_ld != ld:
                    scale_ld = clamped_ld / ld
                    target_e = st.east_m + de * scale_ld
                    target_n = st.north_m + dn * scale_ld
            else:
                target_e = st.east_m + (vx / spd) * 0.75
                target_n = st.north_m + (vy / spd) * 0.75

        forward = self.controller_mode == "v6_online" or self.mission.mission_name in SCENARIOS
        if forward and self.state != "STAGING":
            target_e, target_n = self.geofence.forward_target(
                (st.east_m, st.north_m), (target_e, target_n))
            if math.hypot(target_e-st.east_m, target_n-st.north_m) <= 0.10 or spd <= 0.02:
                target_e, target_n, spd = st.east_m, st.north_m, 0.
            yaw_cmd = math.atan2(target_n-st.north_m, target_e-st.east_m) if spd else st.yaw_rad
        else:
            if self.geofence.enabled and len(self.geofence.safe_polygon) >= 3:
                ok_t, dist_t = self.geofence.check_point(target_e, target_n, use_safe=True)
                ok_cur, _ = self.geofence.check_point(st.east_m, st.north_m, use_safe=False)
                if (not ok_t) and (self.state != "STAGING" or ok_cur):
                    cx, cy = polygon_centroid(self.geofence.safe_polygon)
                    pull_x = cx - st.east_m
                    pull_y = cy - st.north_m
                    pn = max(1e-3, math.hypot(pull_x, pull_y))
                    blend = clamp((-dist_t) / 2.5, 0.3, 1.0)
                    target_e = target_e * (1.0 - blend) + (st.east_m + pull_x / pn * 2.0) * blend
                    target_n = target_n * (1.0 - blend) + (st.north_m + pull_y / pn * 2.0) * blend
                    spd = min(spd, max_speed * 0.75)

            target_e, target_n = self.geofence.constrain_target(target_e, target_n)
            yaw_cmd = math.atan2(target_n - st.north_m, target_e - st.east_m) if spd > 0.08 else ref["yaw"]
        self._last_targets[bid] = (round(target_e, 2), round(target_n, 2))
        self._last_dispatched_vel[bid] = (spd * math.cos(yaw_cmd), spd * math.sin(yaw_cmd))
        self.fleet.send_goto(bid, target_e, target_n, spd, yaw_cmd)

    def _drive_boat(
        self,
        bid: str,
        st: BoatState,
        ref: Dict[str, float],
        all_states: Dict[str, BoatState],
        max_speed: float,
        feedforward: bool,
        avoid_intruder: bool,
        ahead_ref: Optional[Dict[str, float]] = None,
    ) -> None:
        ex = ref["x"] - st.east_m
        ey = ref["y"] - st.north_m
        vx_nom = (ref["vx"] if feedforward else 0.0) + self.kp_pos * ex
        vy_nom = (ref["vy"] if feedforward else 0.0) + self.kp_pos * ey

        vx_avoid = 0.0
        vy_avoid = 0.0
        max_threat = 0.0
        barriers: List[Tuple[float, float, float]] = []

        # 1) 动态入侵船避障（区分 online_avoid 完整绕行 vs preplanned_track 仅近距紧急防碰屏障）
        is_preplanned = (
            self.mission.has_preplanned_avoidance
            and self.mission.transform.tracking_mode == "preplanned_track"
        )
        if avoid_intruder and self.mission.intruder_track and "usv3" in all_states and bid != "usv3":
            ist = all_states["usv3"]
            if ist.connected:
                rx = st.east_m - ist.east_m
                ry = st.north_m - ist.north_m
                d = math.hypot(rx, ry)
                safe_r = st.hull_radius_m + ist.hull_radius_m + (0.04 if is_preplanned else self.intruder_safe_margin_m)
                rep_r = (safe_r + 0.14) if is_preplanned else min(self.perception_mask_radius_m, safe_r + self.intruder_repulse_dist_m)
                if 1e-3 < d <= self.perception_mask_radius_m and d < rep_r:
                    ux, uy = rx / d, ry / d
                    vrx = st.vx_mps - ist.vx_mps
                    vry = st.vy_mps - ist.vy_mps
                    closing = -(rx * vrx + ry * vry) / d
                    if closing > -0.15 or d < safe_r + (0.08 if is_preplanned else 2.0):
                        threat = clamp((rep_r - d) / max(0.14, rep_r - safe_r), 0.0, 1.0)
                        max_threat = max(max_threat, threat * (0.40 if is_preplanned else 1.0))
                        iv_n = math.hypot(ist.vx_mps, ist.vy_mps)
                        if iv_n > 0.15:
                            px, py = -ist.vy_mps / iv_n, ist.vx_mps / iv_n
                        else:
                            px, py = -uy, ux
                        side_dot = rx * px + ry * py
                        if abs(side_dot) > 0.4:
                            if side_dot < 0:
                                px, py = -px, -py
                        else:
                            if py > 0:
                                px, py = -px, -py
                        gain_intr = 0.75 if is_preplanned else self.avoid_gain_intruder
                        push = gain_intr * (threat ** 1.2)
                        vx_avoid += (ux * 0.85 + px * (0.85 + self.colregs_starboard_bias)) * push
                        vy_avoid += (uy * 0.85 + py * (0.85 + self.colregs_starboard_bias)) * push
                        if d < safe_r + (0.08 if is_preplanned else 1.6):
                            barriers.append((ux, uy, (0.20 if is_preplanned else 0.35) + 0.90 * threat))

        # 2) 静态浮标（YAML + 自定义）避障
        for b in self.mission.buoys:
            rx = st.east_m - b["x"]
            ry = st.north_m - b["y"]
            d = math.hypot(rx, ry)
            safe_r = b["radius_m"] + b["safety_buffer_m"] + st.hull_radius_m + 0.6
            rep_r = safe_r + self.buoy_repulse_margin_m
            if 1e-3 < d < rep_r:
                ux, uy = rx / d, ry / d
                threat = clamp((rep_r - d) / max(0.5, rep_r - safe_r), 0.0, 1.0)
                max_threat = max(max_threat, threat)
                tx, ty = -uy, ux
                if vx_nom * tx + vy_nom * ty < 0:
                    tx, ty = -tx, -ty
                push = self.avoid_gain_buoy * (threat ** 1.15)
                vx_avoid += (ux * 1.0 + tx * 0.85) * push
                vy_avoid += (uy * 1.0 + ty * 0.85) * push
                if d < safe_r + 2.0:
                    barriers.append((ux, uy, 0.35 + 1.1 * threat))

        # 3) 编队内船间防碰（按当前编队标称边长自适应上限，防止缩小队形时误触自排斥）
        nom_edge_now = max(1.2, self.mission.nominal_edge_length_m * self.mission.transform.radius_scale * self.morph_target_radius)
        eff_inter_rep = min(self.inter_usv_repulse_dist_m, max(st.hull_radius_m * 2.4 + 0.35, nom_edge_now * 0.68))
        eff_inter_safe = min(self.inter_usv_safe_dist_m, max(st.hull_radius_m * 2.2 + 0.12, eff_inter_rep - 0.35))
        peer_ids = list(all_states.keys()) if self.state in ("RETURNING", "STAGING") else list(self.mission.active_boats)
        for other_id in peer_ids:
            if other_id == bid:
                continue
            ost = all_states.get(other_id)
            if not ost or not ost.connected:
                continue
            rx = st.east_m - ost.east_m
            ry = st.north_m - ost.north_m
            d = math.hypot(rx, ry)
            if 1e-3 < d < eff_inter_rep:
                ux, uy = rx / d, ry / d
                threat = clamp(
                    (eff_inter_rep - d)
                    / max(0.30, eff_inter_rep - eff_inter_safe),
                    0.0,
                    1.0,
                )
                max_threat = max(max_threat, threat * 0.85)
                # 仅保留径向排斥，去掉固定顺时针切向旋涡项（避免船间近距时相互甩圈）
                push = self.avoid_gain_usv * (threat ** 1.1)
                vx_avoid += ux * 1.1 * push
                vy_avoid += uy * 1.1 * push
                if d < eff_inter_safe + 0.45:
                    barriers.append((ux, uy, 0.25 + 0.9 * threat))

        nom_weight = 1.0 - 0.58 * max_threat
        vx = vx_nom * nom_weight + vx_avoid
        vy = vy_nom * nom_weight + vy_avoid

        for ux, uy, min_out in barriers:
            v_out = vx * ux + vy * uy
            if v_out < min_out:
                vx += (min_out - v_out) * ux
                vy += (min_out - v_out) * uy

        self._dispatch_velocity_target(bid, st, ref, vx, vy, max_speed, ahead_ref,
                                       feedforward, allow_ahead_blend=max_threat < 0.05)

    def _update_metrics(
        self, states: Dict[str, BoatState], refs: Dict[str, Dict[str, float]]
    ) -> None:
        active = [b for b in self.mission.active_boats if b not in self.degraded_boats]
        per_err: Dict[str, float] = {}
        for bid in active:
            st = states.get(bid)
            rf = refs.get(bid)
            if st and rf:
                e_val = math.hypot(st.east_m - rf["x"], st.north_m - rf["y"])
                per_err[bid] = round(e_val, 3)
                if self.state == "RUNNING":
                    self._run_err_sq_sum += e_val * e_val
                    self._run_err_count += 1
        mean_err = sum(per_err.values()) / len(per_err) if per_err else 0.0
        max_err = max(per_err.values()) if per_err else 0.0
        run_rmse = math.sqrt(self._run_err_sq_sum / self._run_err_count) if self._run_err_count > 0 else 0.0

        edges: Dict[str, float] = {}
        edge_err_rms = 0.0
        nom = self.mission.nominal_edge_length_m * self.mission.transform.radius_scale * self.morph_target_radius
        if self.mission.mission_mode == "routes":
            # 独立航线没有标称队形边长。
            pass
        elif len(active) == 2 and all(b in states for b in active):
            sa, sb = states[active[0]], states[active[1]]
            dp = math.hypot(sa.east_m - sb.east_m, sa.north_m - sb.north_m)
            edges = {"pair": round(dp, 3)}
            edge_err_rms = abs(dp - nom)
        elif len(active) >= 3 and all(b in states for b in active[:3]):
            s0, s1, s2 = states[active[0]], states[active[1]], states[active[2]]
            d01 = math.hypot(s0.east_m - s1.east_m, s0.north_m - s1.north_m)
            d12 = math.hypot(s1.east_m - s2.east_m, s1.north_m - s2.north_m)
            d20 = math.hypot(s2.east_m - s0.east_m, s2.north_m - s0.north_m)
            edges = {"d01": round(d01, 3), "d12": round(d12, 3), "d20": round(d20, 3)}
            edge_err_rms = math.sqrt(((d01 - nom) ** 2 + (d12 - nom) ** 2 + (d20 - nom) ** 2) / 3.0)

        # 全队实时 GPS 质量健康评估（用于室外防飘预警）
        monitored = self.participants()
        hdops = [states[b].hdop for b in monitored if b in states and states[b].connected and states[b].hdop < 90]
        sats = [states[b].satellites for b in monitored if b in states and states[b].connected]
        worst_hdop = round(max(hdops), 2) if hdops else 99.9
        min_sats = min(sats) if sats else 0
        gps_quality = "ok" if (worst_hdop <= 1.8 and min_sats >= 10) else ("warn" if (worst_hdop <= 3.0 and min_sats >= 6) else "bad")

        if any(self.navigation_issue(states.get(b)) for b in monitored):
            gps_quality = "bad"
        min_inter = 999.0
        all_active = list(self.mission.active_boats)
        for i in range(len(all_active)):
            for j in range(i + 1, len(all_active)):
                si, sj = states.get(all_active[i]), states.get(all_active[j])
                if si and sj and si.connected and sj.connected:
                    d = math.hypot(si.east_m - sj.east_m, si.north_m - sj.north_m)
                    min_inter = min(min_inter, d)

        min_intr_clr = 999.0
        if self.mission.intruder_track and "usv3" in states and states["usv3"].connected:
            ist = states["usv3"]
            for bid in active:
                st = states.get(bid)
                if st and st.connected:
                    clr = math.hypot(st.east_m - ist.east_m, st.north_m - ist.north_m) - (
                        st.hull_radius_m + ist.hull_radius_m
                    )
                    min_intr_clr = min(min_intr_clr, clr)

        min_buoy_clr = 999.0
        for b in self.mission.buoys:
            for bid in active:
                st = states.get(bid)
                if st and st.connected:
                    clr = math.hypot(st.east_m - b["x"], st.north_m - b["y"]) - (
                        b["radius_m"] + st.hull_radius_m
                    )
                    min_buoy_clr = min(min_buoy_clr, clr)

        min_obs_clr = min(min_intr_clr, min_buoy_clr)
        gf_ok = True
        min_wall_clr = 999.0
        if self.geofence.enabled:
            for bid in monitored:
                st = states.get(bid)
                if st and st.connected:
                    ok_p, dist_raw = self.geofence.check_point(st.east_m, st.north_m, use_safe=False)
                    # 船体边缘距围栏外墙净空 (扣除船体半径)
                    min_wall_clr = min(min_wall_clr, dist_raw - st.hull_radius_m)
                    if not ok_p:
                        gf_ok = False

        if self.state == "RUNNING":
            self._run_min_inter_usv_m = min(self._run_min_inter_usv_m, min_inter)
            self._run_min_obstacle_clearance_m = min(self._run_min_obstacle_clearance_m, min_obs_clr)
            if self.geofence.enabled:
                self._run_min_wall_clearance_m = min(self._run_min_wall_clearance_m, min_wall_clr)

        # 5x25m 协议级实时/完赛体检审计 (零碰撞、零越界、船体表面净空 > 0)
        peer_hull_gap = (self._run_min_inter_usv_m - 0.76) if self._run_min_inter_usv_m < 900 else 999.0
        audit_ok = (
            (self._run_err_count > 0) and not self.degraded_boats
            and (peer_hull_gap > 0.15)
            and (self._run_min_obstacle_clearance_m > 0.05 or not self.mission.intruder_track)
            and (self._run_min_wall_clearance_m > 0.0 or not self.geofence.enabled)
        )
        if self.controller_mode == "v6_online":
            audit_ok = audit_ok and self.state == "COMPLETED"
        protocol_audit = {
            "passed": bool(audit_ok),
            "rmse_m": round(run_rmse, 3),
            "min_peer_hull_gap_m": round(peer_hull_gap, 3) if peer_hull_gap < 900 else None,
            "min_obs_hull_gap_m": round(self._run_min_obstacle_clearance_m, 3) if self._run_min_obstacle_clearance_m < 900 else None,
            "min_wall_hull_gap_m": round(self._run_min_wall_clearance_m, 3) if self._run_min_wall_clearance_m < 900 else None,
            "end_edge_err_m": round(edge_err_rms, 3),
        }

        self.metrics.update(
            {
                "per_boat_err_m": per_err,
                "mean_err_m": round(mean_err, 3),
                "max_err_m": round(max_err, 3),
                "run_rmse_m": round(run_rmse, 3),
                "edge_lengths_m": edges,
                "edge_err_rms_m": round(edge_err_rms, 3),
                "min_inter_usv_m": round(min_inter, 3),
                "min_intruder_clearance_m": round(min_intr_clr, 3),
                "min_buoy_clearance_m": round(min_buoy_clr, 3),
                "min_obstacle_clearance_m": round(min_obs_clr, 3),
                "min_wall_clearance_m": round(min_wall_clr, 3) if min_wall_clr < 900 else 999.0,
                "run_min_inter_usv_m": round(self._run_min_inter_usv_m, 3),
                "run_min_obstacle_clearance_m": round(self._run_min_obstacle_clearance_m, 3),
                "run_min_wall_clearance_m": round(self._run_min_wall_clearance_m, 3) if self._run_min_wall_clearance_m < 900 else 999.0,
                "protocol_audit": protocol_audit,
                "controller_mode": self.controller_mode,
                "v4_online": self.v4_engine.get_telemetry(),
                "v6_online": dict(self.v6_engine.telemetry),
                "gps_health": {"worst_hdop": worst_hdop, "min_satellites": min_sats, "quality": gps_quality},
                "geofence_ok": gf_ok,
            }
        )

    def _progress_pct(self, states: Dict[str, BoatState]) -> float:
        if self.controller_mode == "v6_online" and self.state != "IDLE" and all(b in states for b in IDS):
            if self.state == "COMPLETED":
                return 100.
            distance = min(states[b].east_m-q[0] for b, q in zip(IDS, NOMINAL)) - START_X
            return round(100*clamp(distance/(END_X-START_X), 0., 1.), 1)
        return round(100*clamp(self.sim_time_s/max(0.1, self.mission.duration_s), 0., 1.), 1)

    def get_snapshot(self) -> Dict[str, Any]:
        states = self.fleet.get_states()
        with self._lock:
            mission_summary = self.mission.get_summary()
            gf_validation = self.validate_plan()
            if (self.mission.mission_mode == "routes" and gf_validation["valid"]
                    and self.state in ("IDLE", "COMPLETED", "STAGED")):
                stage = self.route_check(self.mission.boat_tracks, staging=True, states=states)
                stage["at_start"] = stage["valid"] and all(
                    math.hypot(states[b].east_m-tr[0]["x"], states[b].north_m-tr[0]["y"]) <= self.staging_tol_m
                    for b, tr in self.mission.boat_tracks.items())
                gf_validation["stage"] = stage
            start_pos = self.mission.get_start_positions()
            start_slots = {bid: [round(p["x"], 2), round(p["y"], 2)] for bid, p in start_pos.items()}
            if self.mission.intruder_track:
                p0 = self.mission.intruder_track[0]
                start_slots["usv3"] = [round(p0["x"], 2), round(p0["y"], 2)]
            return {
                "participants": self.participants(),
                "paused_from": self.paused_from,
                "hold_status": {k: v["status"] for k, v in self._hold_requests.items()},
                "issues": {b: self.readiness_issue(st) or ("" if self.guided(st) else "检查程序档与解锁")
                           for b, st in states.items()},
                "sim_mode": self.fleet.is_sim(),
                "run_mode": self.fleet.run_mode(),
                "hydro_env": self.fleet.get_hydro_env(),
                "origin": {"lat": self.mission.origin_lat, "lon": self.mission.origin_lon},
                "state": self.state,
                "status_message": self.status_message,
                "sim_time_s": round(self.sim_time_s, 2),
                "duration_s": round(self.mission.duration_s, 2),
                "current_phase": self.mission.sample_phase(self.sim_time_s),
                "dock_slots": dict(self.dock_slots),
                "start_slots": start_slots,
                "progress_pct": self._progress_pct(states),
                "degraded_boats": sorted(self.degraded_boats),
                "morph": self.get_morph_state(),
                "params": self.get_params(),
                "disturbances": self.fleet.get_disturbances(),
                "boats": {bid: st.to_dict() for bid, st in states.items()},
                "trails": {bid: list(dq) for bid, dq in self.live_trails.items()},
                "targets": dict(self._last_targets),
                "mission": mission_summary,
                "geofence": self.geofence.to_dict(),
                "geofence_validation": gf_validation,
                "metrics": dict(self.metrics),
                "recording": self.recorder.status() if self.recorder else {"recording": False},
                "events": list(self.events)[:20],
            }
