"""
多船通信与 6-DOF 水动力学仿真 / 真机 HITL 抽象层:
  - SimFleetLink (--sim): 基于 Fossen 6-DOF 非线性水动力学 + 3D Gerstner 波浪场 + 双桨推进器模型
  - RealFleetLink (--real): 面向实船 ROS1 MAVROS Agent 的分布式 UDP-JSON 协调器（支持 usv3 虚拟/实船热切换）
  - HitlFleetLink (--hitl): 真机硬件在环（真遥控器 + 真 Pixhawk + 真 Jetson + 真 5GHz Wi-Fi 通信链路，
    水面物理运动由 Mac 端 Fossen 6-DOF 水动力学模型实时闭环积分，室内拔掉电调动力电即可零风险全链路联调）
"""
import json
import math
import os
import random
import re
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict, replace
from typing import Any, Deque, Dict, List, Optional, Tuple

from core.geo import (
    clamp,
    compass_deg_to_enu_yaw,
    enu_to_latlon,
    enu_yaw_to_compass_deg,
    latlon_to_enu,
    wrap_angle_rad,
)
from core.hydrodynamics import (
    FossenUSV6DOF,
    HydroEnvironment,
    SEA_STATE_PRESETS,
    USV6DOFState,
)


@dataclass
class BoatState:
    """Scalar telemetry fields allow independent snapshots via dataclasses.replace."""

    boat_id: str
    name: str
    boat_label: str
    role: str  # "formation" | "intruder"
    source_mode: str  # "sim" | "real" | "virtual" | "hitl"
    color: str
    hull_radius_m: float = 0.65
    host: str = "127.0.0.1"
    agent_port: int = 15100

    connected: bool = False
    fc_connected: bool = False
    fc_mode: str = ""
    fc_age_s: float = 999.0
    gps_age_s: float = 999.0
    heading_age_s: float = 999.0
    hold_ack: str = ""
    last_rx_ts: float = 0.0
    link_age_s: float = 999.0
    rtt_ms: float = 0.0
    packet_loss_pct: float = 0.0

    armed: bool = False
    mode: str = "HOLD"
    rc_ch1: int = 1500
    rc_ch3: int = 1500
    rc_ch5: int = 1501
    rc_ch6: int = 1951
    rc_takeover: bool = False

    lat: float = 0.0
    lon: float = 0.0
    east_m: float = 0.0
    north_m: float = 0.0
    heave_m: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_rad: float = 0.0
    heading_deg: float = 90.0
    speed_mps: float = 0.0
    sway_mps: float = 0.0
    yaw_rate_dps: float = 0.0
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    pwm_left: int = 1500
    pwm_right: int = 1500
    gps_fix: int = 3
    satellites: int = 16
    hdop: float = 0.9
    battery_v: float = 12.2
    gps_stamp_s: float = 0.0
    gps_seq: int = 0
    vel_enu_valid: bool = False
    imu_r_radps: float = 0.0

    manual_throttle: float = 0.0
    manual_steer: float = 0.0
    command_ts: Optional[float] = None
    command_speed_mps: Optional[float] = None
    ack_speed_mps: Optional[float] = None
    command_yaw_rad: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in (
            "east_m",
            "north_m",
            "heave_m",
            "roll_deg",
            "pitch_deg",
            "speed_mps",
            "sway_mps",
            "yaw_rate_dps",
            "vx_mps",
            "vy_mps",
            "heading_deg",
            "battery_v",
            "link_age_s",
            "rtt_ms",
            "packet_loss_pct",
            "hdop",
        ):
            d[k] = round(float(d[k]), 2)
        d["yaw_rad"] = round(float(d["yaw_rad"]), 4)
        d["lat"] = round(float(d["lat"]), 7)
        d["lon"] = round(float(d["lon"]), 7)
        return d


class _HydroBoatSim:
    """单艘 6-DOF 水动力学船体容器（含延迟指令队列与 Fossen 模型）。"""

    def __init__(self, state: BoatState):
        self.state = state
        self.model = FossenUSV6DOF(hull_radius_m=state.hull_radius_m)
        self.phys = USV6DOFState(e=state.east_m, n=state.north_m, yaw=state.yaw_rad)
        self.cmd_type: str = "hold"
        self.target_e: float = state.east_m
        self.target_n: float = state.north_m
        self.target_speed: float = 0.0
        self.target_yaw: float = state.yaw_rad
        self.cmd_ts: float = 0.0
        self.cmd_queue: Deque[Tuple[float, str, float, float, float, float]] = deque(maxlen=64)
        self.last_agent_s = self.last_nav_s = -math.inf
        self.nav_speed = self.ramped_speed = 0.0
        self.rx_queue: Deque[Tuple[float, BoatState]] = deque(maxlen=256)
        self.delivered = replace(state)
        self.fc_rc_out: List[int] = [1500, 1500, 1500, 1500]


class BaseFleetLink:
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def set_origin(self, lat: float, lon: float) -> None:
        raise NotImplementedError

    def get_states(self) -> Dict[str, BoatState]:
        raise NotImplementedError

    def get_state(self, boat_id: str) -> Optional[BoatState]:
        raise NotImplementedError

    def send_goto(
        self, boat_id: str, target_e: float, target_n: float, speed_mps: float, yaw_rad: float
    ) -> None:
        raise NotImplementedError

    def send_hold(self, boat_id: str, command_id: str = "") -> None:
        raise NotImplementedError

    def send_arm(self, boat_id: str, arm: bool) -> Tuple[bool, str]:
        raise NotImplementedError

    def send_mode(self, boat_id: str, mode: str) -> Tuple[bool, str]:
        raise NotImplementedError

    def get_disturbances(self) -> Dict[str, float]:
        return {
            "current_e_mps": 0.0,
            "current_n_mps": 0.0,
            "gps_noise_m": 0.0,
            "comm_delay_ms": 0.0,
            "packet_loss_pct": 0.0,
        }

    def set_disturbances(self, updates: Dict[str, Any]) -> Tuple[bool, Dict[str, float], str]:
        return False, self.get_disturbances(), "纯实船模式不支持人工注入扰动"

    def get_hydro_env(self) -> Dict[str, Any]:
        return HydroEnvironment(wave_height_m=0.0, wind_speed_mps=0.0).to_dict()

    def set_hydro_env(self, updates: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
        return False, self.get_hydro_env(), "纯实船模式由真实湖面环境决定"

    def get_wave_clock(self) -> float:
        return time.time() % 10000.0

    def configure_boat(
        self,
        boat_id: str,
        mode: Optional[str] = None,
        host: Optional[str] = None,
        agent_port: Optional[int] = None,
    ) -> Tuple[bool, str]:
        return False, "当前模式不支持修改船只通信配置"

    def sim_set_rc(self, boat_id: str, ch5: Optional[int] = None, ch6: Optional[int] = None) -> Tuple[bool, str]:
        return False, "当前为实船/HITL 模式，请拨动物理遥控器 CH5/CH6"

    def sim_set_stick(self, boat_id: str, throttle: float, steer: float) -> Tuple[bool, str]:
        return False, "当前为实船/HITL 模式，请使用物理遥控器摇杆"

    def sim_set_battery(self, boat_id: str, voltage: float) -> Tuple[bool, str]:
        return False, "当前模式不支持修改电池电压"

    def sim_teleport(self, positions: Dict[str, Tuple[float, float, float]]) -> Tuple[bool, str]:
        return False, "实船模式不支持瞬移"

    def is_sim(self) -> bool:
        return False

    def run_mode(self) -> str:
        return "sim" if self.is_sim() else "real"


class SimFleetLink(BaseFleetLink):
    """20Hz Fossen 6-DOF 非线性水动力学 + 3D 波浪多船仿真器。"""

    def __init__(self, cfg: Dict[str, Any], *, virtual_clock_sim: Optional[bool] = None):
        self.cfg = cfg
        self.origin_lat = float(cfg["origin"]["lat"])
        self.origin_lon = float(cfg["origin"]["lon"])
        sim_cfg = cfg.get("sim", {})
        self.virtual_clock_sim = (bool(sim_cfg.get("virtual_clock_sim", False))
                                  if virtual_clock_sim is None else virtual_clock_sim)
        self._rng = random.Random(sim_cfg.get("seed", 1218)) if self.virtual_clock_sim else random
        self.set_controller_profile(cfg.get("controller", {}).get("controller_mode", "classic"))
        self.sim_hz = float(sim_cfg.get("sim_hz", 20.0))
        self.max_speed = float(sim_cfg.get("max_speed_mps", 2.4))
        self.base_noise_pos = float(sim_cfg.get("noise_pos_m", 0.02))

        self.hydro_env = HydroEnvironment(
            wave_height_m=float(sim_cfg.get("wave_height_m", 0.03)),
            wavelength_m=float(sim_cfg.get("wavelength_m", 7.5)),
            wave_dir_deg=float(sim_cfg.get("wave_dir_deg", 55.0)),
            wind_speed_mps=float(sim_cfg.get("wind_speed_mps", 0.6)),
            wind_dir_deg=float(sim_cfg.get("wind_dir_deg", 65.0)),
        )
        self._wave_t: float = 0.0

        self.disturbances: Dict[str, float] = {
            "current_e_mps": 0.0,
            "current_n_mps": 0.0,
            "gps_noise_m": self.base_noise_pos,
            "comm_delay_ms": 0.0,
            "packet_loss_pct": 0.0,
        }

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._boats: Dict[str, _HydroBoatSim] = {}

        self.set_disturbances(sim_cfg)
        default_pos = {
            "usv0": (3.75, 0.0, 0.37),
            "usv1": (1.875, 1.083, -0.29),
            "usv2": (1.875, -1.083, -0.15),
            "usv3": (23.0, 0.0, math.pi),
        }
        now = self._clock()
        for bid, bcfg in cfg.get("fleet", {}).items():
            e0, n0, y0 = default_pos.get(bid, (0.0, 0.0, 0.0))
            lat, lon = enu_to_latlon(e0, n0, self.origin_lat, self.origin_lon)
            st = BoatState(
                boat_id=bid,
                name=str(bcfg.get("name", bid)),
                boat_label=str(bcfg.get("boat_label", bid)),
                role=str(bcfg.get("role", "formation")),
                source_mode="sim",
                color=str(bcfg.get("color", "#38bdf8")),
                hull_radius_m=float(bcfg.get("hull_radius_m", 0.65)),
                host=str(bcfg.get("host", "127.0.0.1")),
                agent_port=int(bcfg.get("agent_port", 15100)),
                connected=True,
                last_rx_ts=now,
                link_age_s=0.0,
                rtt_ms=10.0,
                packet_loss_pct=0.0,
                armed=True,
                mode="GUIDED",
                rc_ch5=1951,
                rc_ch6=1051,
                rc_takeover=False,
                lat=lat,
                lon=lon,
                east_m=e0,
                north_m=n0,
                yaw_rad=y0,
                heading_deg=enu_yaw_to_compass_deg(y0),
                gps_fix=5,
                satellites=18,
                hdop=0.7,
                battery_v=12.4,
            )
            self._boats[bid] = _HydroBoatSim(st)

    def set_controller_profile(self, mode: str) -> None:
        """Explicit simulator settings also allow matched legacy A/B runs."""
        sim = self.cfg.get("sim", {})
        self.common_forcing = mode == "v6_online" or bool(sim.get("common_forcing", False))
        self.speed_gates = bool(sim.get("speed_gates", mode == "v6_online"))

    def is_sim(self) -> bool:
        return True

    def run_mode(self) -> str:
        return "sim"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="SimFleetLink6DOF", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def set_origin(self, lat: float, lon: float) -> None:
        with self._lock:
            self.origin_lat = float(lat)
            self.origin_lon = float(lon)
            for b in self._boats.values():
                b.state.lat, b.state.lon = enu_to_latlon(
                    b.state.east_m, b.state.north_m, self.origin_lat, self.origin_lon
                )

    def get_wave_clock(self) -> float:
        return round(self._wave_t, 3)

    def get_hydro_env(self) -> Dict[str, Any]:
        with self._lock:
            d = self.hydro_env.to_dict()
            d["wave_t"] = round(self._wave_t, 3)
            return d

    def set_hydro_env(self, updates: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
        with self._lock:
            preset = updates.get("sea_state") or updates.get("preset")
            if preset and str(preset) in SEA_STATE_PRESETS:
                for k, v in SEA_STATE_PRESETS[str(preset)].items():
                    setattr(self.hydro_env, k, float(v))
            limits = {
                "wave_height_m": (0.0, 0.8),
                "wavelength_m": (4.0, 25.0),
                "wave_dir_deg": (-180.0, 180.0),
                "wind_speed_mps": (0.0, 12.0),
                "wind_dir_deg": (-180.0, 180.0),
                "current_e_mps": (-0.8, 0.8),
                "current_n_mps": (-0.8, 0.8),
            }
            for k, (lo, hi) in limits.items():
                if k in updates and updates[k] is not None:
                    setattr(self.hydro_env, k, round(clamp(float(updates[k]), lo, hi), 3))
            self.disturbances["current_e_mps"] = self.hydro_env.current_e_mps
            self.disturbances["current_n_mps"] = self.hydro_env.current_n_mps
            return True, self.get_hydro_env(), "3D 水动力学海况与风浪参数已实时生效"

    def get_disturbances(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.disturbances)

    def set_disturbances(self, updates: Dict[str, Any]) -> Tuple[bool, Dict[str, float], str]:
        limits = {
            "current_e_mps": (-0.8, 0.8),
            "current_n_mps": (-0.8, 0.8),
            "gps_noise_m": (0.0, 1.5),
            "comm_delay_ms": (0.0, 1000.0),
            "packet_loss_pct": (0.0, 60.0),
        }
        with self._lock:
            for k, (lo, hi) in limits.items():
                if k in updates and updates[k] is not None:
                    self.disturbances[k] = round(clamp(float(updates[k]), lo, hi), 3)
            self.hydro_env.current_e_mps = self.disturbances["current_e_mps"]
            self.hydro_env.current_n_mps = self.disturbances["current_n_mps"]
            return True, dict(self.disturbances), "仿真扰动参数已更新"

    def configure_boat(
        self,
        boat_id: str,
        mode: Optional[str] = None,
        host: Optional[str] = None,
        agent_port: Optional[int] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            b = self._boats.get(boat_id)
            if not b:
                return False, f"未知船只 {boat_id}"
            if host:
                b.state.host = str(host).strip()
            if agent_port is not None:
                b.state.agent_port = int(agent_port)
            fcfg = self.cfg.get("fleet", {}).get(boat_id)
            if fcfg is not None:
                if mode in ("virtual", "real"):
                    fcfg["mode"] = mode
                if host:
                    fcfg["host"] = b.state.host
                if agent_port is not None:
                    fcfg["agent_port"] = b.state.agent_port
            return True, f"已更新 {boat_id} 船队配置"

    def _clock(self) -> float:
        return self._wave_t if self.virtual_clock_sim else time.time()

    def _snapshot(self, b: _HydroBoatSim) -> BoatState:
        if not self.virtual_clock_sim or not (self.disturbances["comm_delay_ms"] or self.disturbances["packet_loss_pct"]):
            return replace(b.state)
        age = self._wave_t - b.delivered.last_rx_ts
        return replace(b.delivered, link_age_s=age, connected=age <= float(self.cfg.get("network", {}).get("link_timeout_s", 5.)))

    def get_states(self) -> Dict[str, BoatState]:
        with self._lock:
            return {bid: self._snapshot(b) for bid, b in self._boats.items()}

    def get_state(self, boat_id: str) -> Optional[BoatState]:
        with self._lock:
            b = self._boats.get(boat_id)
            return self._snapshot(b) if b else None

    def send_goto(
        self, boat_id: str, target_e: float, target_n: float, speed_mps: float, yaw_rad: float
    ) -> None:
        with self._lock:
            b = self._boats.get(boat_id)
            if not b:
                return
            b.state.command_ts = self._clock()
            b.state.command_speed_mps = speed_mps
            b.state.command_yaw_rad = yaw_rad
            loss = self.disturbances["packet_loss_pct"]
            if loss > 0.0 and self._rng.random() * 100.0 < loss:
                return
            delay_s = self.disturbances["comm_delay_ms"] / 1000.0
            deliver_ts = self._clock() + delay_s
            spd = clamp(float(speed_mps), 0.0, self.max_speed)
            if delay_s <= (0.0 if self.virtual_clock_sim else 0.005):
                b.cmd_type = "goto"
                b.target_e = float(target_e)
                b.target_n = float(target_n)
                b.target_speed = spd
                b.target_yaw = float(yaw_rad)
                b.cmd_ts = self._clock()
            else:
                b.cmd_queue.append((deliver_ts, "goto", float(target_e), float(target_n), spd, float(yaw_rad)))

    def send_hold(self, boat_id: str, command_id: str = "") -> None:
        with self._lock:
            b = self._boats.get(boat_id)
            if not b:
                return
            b.cmd_queue.clear()
            b.cmd_type = "hold"
            b.target_speed = 0.0
            b.cmd_ts = self._clock()
            b.state.command_ts, b.state.command_speed_mps = b.cmd_ts, 0.0
            b.state.command_yaw_rad = b.state.yaw_rad
            b.state.ack_speed_mps = None
            b.nav_speed = b.ramped_speed = 0.0
            b.model.reset_controller()

    def send_arm(self, boat_id: str, arm: bool) -> Tuple[bool, str]:
        return self.sim_set_rc(boat_id, ch6=(1051 if arm else 1951))

    def send_mode(self, boat_id: str, mode: str) -> Tuple[bool, str]:
        m = mode.upper()
        with self._lock:
            b = self._boats.get(boat_id)
            if not b:
                return False, f"未知船只 {boat_id}"
            if m == "GUIDED":
                b.state.rc_ch5 = 1951
                b.state.mode = "GUIDED"
                b.state.rc_takeover = False
            elif m == "STEERING":
                b.state.rc_ch5 = 1501
                b.state.mode = "STEERING"
                b.state.rc_takeover = True
                b.cmd_type = "hold"
            elif m in ("ACRO", "MANUAL"):
                b.state.rc_ch5 = 1051
                b.state.mode = m
                b.state.rc_takeover = True
                b.cmd_type = "hold"
            elif m == "HOLD":
                b.state.mode = "HOLD"
                b.cmd_type = "hold"
            else:
                return False, f"不支持的模式: {mode}"
            return True, f"{boat_id} 模式已切换为 {b.state.mode}"

    def sim_set_rc(
        self, boat_id: str, ch5: Optional[int] = None, ch6: Optional[int] = None
    ) -> Tuple[bool, str]:
        with self._lock:
            targets = list(self._boats.values()) if boat_id == "all" else (
                [self._boats[boat_id]] if boat_id in self._boats else []
            )
            if not targets:
                return False, f"未知船只 {boat_id}"
            for b in targets:
                if ch5 is not None:
                    v5 = int(ch5)
                    b.state.rc_ch5 = v5
                    if v5 >= 1750:
                        b.state.mode = "GUIDED"
                        b.state.rc_takeover = False
                    elif v5 >= 1360:
                        b.state.mode = "STEERING"
                        b.state.rc_takeover = True
                        b.cmd_type = "hold"
                    else:
                        b.state.mode = "ACRO"
                        b.state.rc_takeover = True
                        b.cmd_type = "hold"
                if ch6 is not None:
                    v6 = int(ch6)
                    b.state.rc_ch6 = v6
                    b.state.armed = v6 <= 1250
                    if not b.state.armed:
                        b.cmd_type = "hold"
                        b.state.manual_throttle = 0.0
                        b.state.manual_steer = 0.0
            return True, f"已更新 {boat_id} 仿真遥控通道"

    def sim_set_stick(self, boat_id: str, throttle: float, steer: float) -> Tuple[bool, str]:
        with self._lock:
            b = self._boats.get(boat_id)
            if not b:
                return False, f"未知船只 {boat_id}"
            b.state.manual_throttle = clamp(float(throttle), -1.0, 1.0)
            b.state.manual_steer = clamp(float(steer), -1.0, 1.0)
            return True, "OK"

    def sim_set_battery(self, boat_id: str, voltage: float) -> Tuple[bool, str]:
        with self._lock:
            targets = list(self._boats.values()) if boat_id == "all" else (
                [self._boats[boat_id]] if boat_id in self._boats else []
            )
            if not targets:
                return False, f"未知船只 {boat_id}"
            for b in targets:
                b.state.battery_v = clamp(float(voltage), 8.0, 26.0)
            return True, f"已设置 {boat_id} 仿真电压为 {voltage:.1f}V"

    def sim_teleport(self, positions: Dict[str, Tuple[float, float, float]]) -> Tuple[bool, str]:
        with self._lock:
            for bid, (e, n, yaw) in positions.items():
                b = self._boats.get(bid)
                if not b:
                    continue
                b.phys = USV6DOFState(e=float(e), n=float(n), yaw=wrap_angle_rad(float(yaw)))
                b.model.reset_controller()
                b.state.east_m = b.phys.e
                b.state.north_m = b.phys.n
                b.state.heave_m = 0.0
                b.state.roll_deg = 0.0
                b.state.pitch_deg = 0.0
                b.state.yaw_rad = b.phys.yaw
                b.state.heading_deg = enu_yaw_to_compass_deg(b.phys.yaw)
                b.state.speed_mps = 0.0
                b.state.sway_mps = 0.0
                b.state.yaw_rate_dps = 0.0
                b.state.vx_mps = 0.0
                b.state.vy_mps = 0.0
                b.state.lat, b.state.lon = enu_to_latlon(e, n, self.origin_lat, self.origin_lon)
                b.cmd_type = "hold"
                b.cmd_queue.clear()
                b.rx_queue.clear()
                b.nav_speed = b.ramped_speed = 0.0
                b.last_agent_s = b.last_nav_s = -math.inf
                b.state.ack_speed_mps = b.state.command_ts = b.state.command_speed_mps = None
                b.state.command_yaw_rad = None
                b.state.last_rx_ts = self._clock()
                b.delivered = replace(b.state)
            return True, "已复位仿真船只位置"

    def step_once(self, dt: float) -> None:
        with self._lock:
            now = self._clock()
            self._wave_t += dt
            for b in self._boats.values():
                self._step_boat(b, dt, now)

    def _loop(self) -> None:
        dt = 1.0 / max(5.0, self.sim_hz)
        while not self._stop_evt.is_set():
            t_start = time.time()
            self.step_once(dt)
            elapsed = time.time() - t_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    def _step_boat(self, b: _HydroBoatSim, dt: float, now: float) -> None:
        st = b.state
        st.connected = True
        st.last_rx_ts = now
        st.link_age_s = 0.0
        st.rtt_ms = round(10.0 + self.disturbances["comm_delay_ms"] * 2.0 + self._rng.uniform(0.0, 3.0), 1)
        st.packet_loss_pct = self.disturbances["packet_loss_pct"]

        while b.cmd_queue and b.cmd_queue[0][0] <= now + 1e-9:
            _, ctype, te, tn, spd, tyaw = b.cmd_queue.popleft()
            b.cmd_type = ctype
            b.target_e = te
            b.target_n = tn
            b.target_speed = spd
            b.target_yaw = tyaw
            b.cmd_ts = now

        left_cmd, right_cmd = 0.0, 0.0
        if not st.armed:
            left_cmd, right_cmd = 0.0, 0.0
        elif st.mode in ("STEERING", "ACRO", "MANUAL"):
            thr = st.manual_throttle
            str_c = st.manual_steer  # >0 右转 => 左桨大右桨小
            left_cmd = clamp(thr + str_c * 0.75, -1.0, 1.0)
            right_cmd = clamp(thr - str_c * 0.75, -1.0, 1.0)
        elif st.mode == "GUIDED" and b.cmd_type == "goto" and (now - b.cmd_ts) < 2.5:
            speed = b.target_speed
            if self.speed_gates:
                # Agent ACK and downstream navigation gate are separate clocks.
                if speed <= 0.02:
                    st.ack_speed_mps = None
                    b.nav_speed = b.ramped_speed = 0.0
                else:
                    if (now - b.last_agent_s >= 0.4 - 1e-9 and
                            (st.ack_speed_mps is None or abs(speed - st.ack_speed_mps) >= 0.07)):
                        st.ack_speed_mps = max(0.2, speed)
                        b.last_agent_s = now
                    if now - b.last_nav_s >= 0.5 - 1e-9 and st.ack_speed_mps is not None:
                        b.nav_speed = st.ack_speed_mps
                        b.last_nav_s = now
                    # Approximate slew and acceleration limits in speed space.
                    b.ramped_speed += clamp(b.nav_speed - b.ramped_speed, -0.65*dt, 0.65*dt)
                speed = b.ramped_speed
            if self.speed_gates and speed == 0.0:
                # Zero-speed agent anchor has no waypoint bearing.
                left_cmd, right_cmd = b.model.compute_guided_thrusters(
                    b.phys, b.phys.e, b.phys.n, 0.0, b.phys.yaw, dt)
            else:
                left_cmd, right_cmd = b.model.compute_guided_thrusters(
                    b.phys, b.target_e, b.target_n, speed, b.target_yaw, dt)

        # 入侵船按基准流场不受人工水流偏航时保持稳定推进，或均采用同一湖面 3D 波浪场
        env = self.hydro_env if self.common_forcing or st.role == "formation" else HydroEnvironment(
            wave_height_m=self.hydro_env.wave_height_m,
            wavelength_m=self.hydro_env.wavelength_m,
            wave_dir_deg=self.hydro_env.wave_dir_deg,
            wind_speed_mps=self.hydro_env.wind_speed_mps * 0.3,
            wind_dir_deg=self.hydro_env.wind_dir_deg,
            current_e_mps=0.0,
            current_n_mps=0.0,
        )
        b.model.step(b.phys, left_cmd, right_cmd, env, self._wave_t, dt)

        # 同步 6-DOF 状态到遥测
        p = b.phys
        gps_sigma = self.disturbances["gps_noise_m"]
        st.east_m = p.e + (self._rng.gauss(0.0, gps_sigma) if gps_sigma > 1e-4 else 0.0)
        st.north_m = p.n + (self._rng.gauss(0.0, gps_sigma) if gps_sigma > 1e-4 else 0.0)
        st.heave_m = p.z
        st.roll_deg = math.degrees(p.roll)
        st.pitch_deg = math.degrees(p.pitch)
        st.yaw_rad = p.yaw
        st.heading_deg = enu_yaw_to_compass_deg(p.yaw)
        st.sway_mps = p.v
        st.yaw_rate_dps = math.degrees(p.r)
        st.vx_mps = p.u * math.cos(p.yaw) - p.v * math.sin(p.yaw)
        st.vy_mps = p.u * math.sin(p.yaw) + p.v * math.cos(p.yaw)
        st.speed_mps = math.hypot(st.vx_mps, st.vy_mps)
        st.pwm_left = p.pwm_left
        st.pwm_right = p.pwm_right
        st.lat, st.lon = enu_to_latlon(st.east_m, st.north_m, self.origin_lat, self.origin_lon)
        if self.virtual_clock_sim:
            st.last_rx_ts = self._wave_t
            # Sample the telemetry radio at 10 Hz independently of physics.
            if int((now + 1e-9)*10) < int((self._wave_t + 1e-9)*10):
                if not st.packet_loss_pct or self._rng.random()*100 >= st.packet_loss_pct:
                    due = self._wave_t + self.disturbances["comm_delay_ms"] / 1000
                    b.rx_queue.append((due, replace(st)))
            while b.rx_queue and b.rx_queue[0][0] <= self._wave_t + 1e-9:
                _, b.delivered = b.rx_queue.popleft()


class RealFleetLink(BaseFleetLink):
    """
    实船分布式 UDP-JSON 通信协调器。
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.origin_lat = float(cfg["origin"]["lat"])
        self.origin_lon = float(cfg["origin"]["lon"])
        net_cfg = cfg.get("network", {})
        self.bind_host = str(net_cfg.get("gcs_bind_host", "0.0.0.0"))
        self.bind_port = int(net_cfg.get("gcs_udp_port", 15000))
        self.link_timeout_s = float(net_cfg.get("link_timeout_s", 2.5))

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._rx_thread: Optional[threading.Thread] = None
        self._virt_thread: Optional[threading.Thread] = None

        self.hydro_env = HydroEnvironment(wave_height_m=0.06, wind_speed_mps=0.5)
        self._wave_t: float = 0.0

        self._states: Dict[str, BoatState] = {}
        self._endpoints: Dict[str, Tuple[str, int]] = {}
        self._virtual_boats: Dict[str, _HydroBoatSim] = {}
        self._rx_timestamps: Dict[str, Deque[float]] = {}
        self._last_seen_ping_ts: Dict[str, float] = {}
        self._gps_glitch_cnt: Dict[str, int] = {}
        self._gps_last_ts: Dict[str, float] = {}
        self._last_command_id = 0
        self._last_ping_sent: float = 0.0
        self._last_bcast_ping_sent: float = 0.0
        self._bcast_cache_ts: float = 0.0
        self._bcast_refresh_thread: Optional[threading.Thread] = None
        self._manual_modes = {
            str(m).upper() for m in cfg.get("rc", {}).get("manual_modes", ["MANUAL", "ACRO", "STEERING", "LOITER"])
        }
        self._bcast_targets: List[str] = ["192.168.7.255", "192.168.200.255", "192.168.43.255", "255.255.255.255"]

        for bid, bcfg in cfg.get("fleet", {}).items():
            smode = str(bcfg.get("mode", "real"))
            host = str(bcfg.get("host", "127.0.0.1"))
            aport = int(bcfg.get("agent_port", 15100))
            st = BoatState(
                boat_id=bid,
                name=str(bcfg.get("name", bid)),
                boat_label=str(bcfg.get("boat_label", bid)),
                role=str(bcfg.get("role", "formation")),
                source_mode=smode,
                color=str(bcfg.get("color", "#38bdf8")),
                hull_radius_m=float(bcfg.get("hull_radius_m", 0.65)),
                host=host,
                agent_port=aport,
                connected=(smode == "virtual"),
                armed=(smode == "virtual"),
                mode=("GUIDED" if smode == "virtual" else "HOLD"),
                rc_ch5=(1951 if smode == "virtual" else 1501),
                rc_ch6=(1051 if smode == "virtual" else 1951),
                gps_fix=(0 if smode == "real" else 5),
                satellites=(0 if smode == "real" else 18),
                hdop=(99.9 if smode == "real" else 0.8),
                battery_v=12.0,
                lat=self.origin_lat,
                lon=self.origin_lon,
            )
            self._states[bid] = st
            self._endpoints[bid] = (host, aport)
            self._rx_timestamps[bid] = deque(maxlen=50)
            if smode == "virtual":
                self._init_virtual_boat(bid, st)

    def _init_virtual_boat(self, bid: str, st: BoatState) -> None:
        st.source_mode = "virtual"
        st.connected = True
        st.armed = True
        st.mode = "GUIDED"
        st.rc_ch5 = 1951
        st.rc_ch6 = 1051
        st.rtt_ms = 0.0
        st.packet_loss_pct = 0.0
        st.gps_fix = 5
        st.satellites = 18
        st.hdop = 0.8
        st.east_m = 41.36 if bid == "usv3" else 0.0
        st.north_m = -32.28 if bid == "usv3" else 0.0
        st.yaw_rad = 1.78 if bid == "usv3" else 0.0
        st.heading_deg = enu_yaw_to_compass_deg(st.yaw_rad)
        st.lat, st.lon = enu_to_latlon(st.east_m, st.north_m, self.origin_lat, self.origin_lon)
        self._virtual_boats[bid] = _HydroBoatSim(st)

    def configure_boat(
        self,
        boat_id: str,
        mode: Optional[str] = None,
        host: Optional[str] = None,
        agent_port: Optional[int] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            st = self._states.get(boat_id)
            if not st:
                return False, f"未知船只 {boat_id}"
            old_endpoint = self._endpoints[boat_id]
            if host:
                st.host = str(host).strip()
            if agent_port is not None:
                st.agent_port = int(agent_port)
            self._endpoints[boat_id] = (st.host, st.agent_port)
            if old_endpoint != self._endpoints[boat_id] and st.source_mode == "real":
                # 新地址必须收到自己的遥测，不继承旧地址的在线和解锁状态。
                st.connected = st.fc_connected = st.armed = False
                st.last_rx_ts = st.rtt_ms = 0.0
                st.hold_ack = ""
                self._rx_timestamps[boat_id].clear()
                self._gps_last_ts.pop(boat_id, None)

            if mode in ("virtual", "real") and mode != st.source_mode:
                if mode == "virtual":
                    self._init_virtual_boat(boat_id, st)
                else:
                    self._virtual_boats.pop(boat_id, None)
                    st.source_mode = "real"
                    st.connected = False
                    st.armed = False
                    st.mode = "HOLD"
                    st.last_rx_ts = 0.0
                    st.link_age_s = 999.0

            fcfg = self.cfg.get("fleet", {}).get(boat_id)
            if fcfg is not None:
                fcfg["mode"] = st.source_mode
                fcfg["host"] = st.host
                fcfg["agent_port"] = st.agent_port
            return True, f"{boat_id} 已热更新为 mode={st.source_mode}, {st.host}:{st.agent_port}"

    def start(self) -> None:
        if self._sock is not None:
            return
        self._stop_evt.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except OSError:
            pass
        self._sock.bind((self.bind_host, self.bind_port))
        self._sock.settimeout(0.25)

        self._rx_thread = threading.Thread(target=self._rx_loop, name="RealFleetRx", daemon=True)
        self._rx_thread.start()
        self._virt_thread = threading.Thread(target=self._virtual_loop, name="VirtualAISLoop", daemon=True)
        self._virt_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._rx_thread:
            self._rx_thread.join(timeout=1.5)
        if self._virt_thread:
            self._virt_thread.join(timeout=1.5)

    def set_origin(self, lat: float, lon: float) -> None:
        with self._lock:
            self.origin_lat = float(lat)
            self.origin_lon = float(lon)
            self._gps_glitch_cnt.clear()
            self._gps_last_ts.clear()
            for bid, st in self._states.items():
                if bid in self._virtual_boats:
                    st.lat, st.lon = enu_to_latlon(st.east_m, st.north_m, self.origin_lat, self.origin_lon)
                elif abs(st.lat) > 0.1 and abs(st.lon) > 0.1:
                    st.east_m, st.north_m = latlon_to_enu(st.lat, st.lon, self.origin_lat, self.origin_lon)

    def get_states(self) -> Dict[str, BoatState]:
        now = time.time()
        with self._lock:
            out: Dict[str, BoatState] = {}
            for bid, st in self._states.items():
                if st.source_mode in ("real", "hitl"):
                    age = now - st.last_rx_ts if st.last_rx_ts > 0 else 999.0
                    st.link_age_s = age
                    st.connected = 0 <= age <= self.link_timeout_s
                    dq = self._rx_timestamps.get(bid)
                    if dq is not None and st.connected:
                        recent = [t for t in dq if now - t <= 3.0]
                        st.packet_loss_pct = round(clamp((1.0 - len(recent) / 30.0) * 100.0, 0.0, 100.0), 1)
                    elif not st.connected:
                        st.packet_loss_pct = 100.0
                else:
                    st.link_age_s = 0.0
                    st.connected = True
                snap = replace(st)
                if st.source_mode in ("real", "hitl"):
                    for name in ("fc_age_s", "gps_age_s", "heading_age_s"):
                        setattr(snap, name, min(999.0, getattr(st, name) + max(0, age)))
                out[bid] = snap
            return out

    def get_state(self, boat_id: str) -> Optional[BoatState]:
        return self.get_states().get(boat_id)

    def next_command_id(self) -> str:
        with self._lock:
            self._last_command_id = max(self._last_command_id + 1, time.time_ns())
            return str(self._last_command_id)

    def _send_udp(self, boat_id: str, payload: Dict[str, Any]) -> None:
        if not self._sock or boat_id not in self._endpoints:
            return
        if payload["cmd"] in ("goto_global", "hold", "arm", "set_mode") and "command_id" not in payload:
            payload["command_id"] = self.next_command_id()
        payload["boat_id"] = boat_id
        payload["ts"] = time.time()
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        try:
            self._sock.sendto(raw, self._endpoints[boat_id])
            if payload["cmd"] in ("goto_global", "hold"):
                with self._lock:
                    st = self._states[boat_id]
                    st.command_ts = payload["ts"]
                    st.command_speed_mps = float(payload.get("speed_mps", 0.0))
                    st.command_yaw_rad = (compass_deg_to_enu_yaw(payload["heading_deg"])
                                          if "heading_deg" in payload else None)
        except OSError:
            pass

    def send_goto(
        self, boat_id: str, target_e: float, target_n: float, speed_mps: float, yaw_rad: float
    ) -> None:
        with self._lock:
            if boat_id in self._virtual_boats:
                vb = self._virtual_boats[boat_id]
                vb.cmd_type = "goto"
                vb.target_e = float(target_e)
                vb.target_n = float(target_n)
                vb.target_speed = float(speed_mps)
                vb.target_yaw = float(yaw_rad)
                vb.cmd_ts = time.time()
                return
            st = self._states.get(boat_id)
            if not st or not st.connected or not st.armed or st.mode != "GUIDED":
                return
            lat, lon = enu_to_latlon(target_e, target_n, self.origin_lat, self.origin_lon)
        self._send_udp(
            boat_id,
            {
                "cmd": "goto_global",
                "lat": lat,
                "lon": lon,
                "speed_mps": round(float(speed_mps), 3),
                "heading_deg": round(enu_yaw_to_compass_deg(yaw_rad), 2),
            },
        )

    def send_hold(self, boat_id: str, command_id: str = "") -> None:
        with self._lock:
            if boat_id in self._virtual_boats:
                vb = self._virtual_boats[boat_id]
                vb.cmd_type = "hold"
                vb.target_speed = 0.0
                return
        self._send_udp(boat_id, {"cmd": "hold", "command_id": command_id or self.next_command_id()})

    def send_arm(self, boat_id: str, arm: bool) -> Tuple[bool, str]:
        with self._lock:
            if boat_id in self._virtual_boats:
                self._virtual_boats[boat_id].state.armed = bool(arm)
                return True, f"虚拟船 {boat_id} 解锁状态 -> {arm}"
        self._send_udp(boat_id, {"cmd": "arm", "value": bool(arm)})
        return True, f"已向 {boat_id} 下发 {'解锁' if arm else '上锁'} 请求（以物理遥控 CH6 为最高优先级）"

    def send_mode(self, boat_id: str, mode: str) -> Tuple[bool, str]:
        with self._lock:
            if boat_id in self._virtual_boats:
                self._virtual_boats[boat_id].state.mode = mode.upper()
                return True, f"虚拟船 {boat_id} 模式 -> {mode.upper()}"
        self._send_udp(boat_id, {"cmd": "set_mode", "mode": mode.upper()})
        return True, f"已向 {boat_id} 下发模式切换 {mode.upper()}（物理遥控 CH5 可随时接管）"

    def sim_teleport(self, positions: Dict[str, Tuple[float, float, float]]) -> Tuple[bool, str]:
        moved = []
        with self._lock:
            for bid, (e, n, yaw) in positions.items():
                if bid in self._virtual_boats:
                    vb = self._virtual_boats[bid]
                    vb.phys = USV6DOFState(e=float(e), n=float(n), yaw=wrap_angle_rad(float(yaw)))
                    vb.state.east_m = vb.phys.e
                    vb.state.north_m = vb.phys.n
                    vb.state.yaw_rad = vb.phys.yaw
                    vb.state.heading_deg = enu_yaw_to_compass_deg(vb.phys.yaw)
                    vb.state.lat, vb.state.lon = enu_to_latlon(e, n, self.origin_lat, self.origin_lon)
                    vb.cmd_type = "hold"
                    moved.append(bid)
        if moved:
            return True, f"已复位虚拟船 {','.join(moved)}"
        return False, "实船不支持瞬移"

    def _compute_fleet_broadcast_targets(self) -> List[str]:
        targets: List[str] = []
        with self._lock:
            hosts = [st.host for st in self._states.values() if st.source_mode in ("real", "hitl") and st.host]
        for h in hosts:
            parts = str(h).strip().split(".")
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                b = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
                if b not in targets and not b.startswith("127."):
                    targets.append(b)
        return targets

    def _refresh_broadcast_targets_async(self) -> None:
        """在后台线程探测本机活跃 IPv4 子网广播地址，绝不阻塞 UDP _rx_loop 遥测接收。"""
        targets = self._compute_fleet_broadcast_targets()
        try:
            if os.name == "nt":
                import ipaddress
                out = subprocess.check_output(["ipconfig"], timeout=2.0, stderr=subprocess.DEVNULL)
                text = out.decode("gbk", errors="ignore")
                ips_in_block: List[str] = []
                for line in text.splitlines():
                    m = re.search(r"(\d+\.\d+\.\d+\.\d+)", line)
                    if not m:
                        if line.strip() == "":
                            ips_in_block.clear()
                        continue
                    val = m.group(1)
                    if val.startswith("255."):
                        if ips_in_block:
                            try:
                                net = ipaddress.IPv4Interface(f"{ips_in_block[-1]}/{val}").network
                                b = str(net.broadcast_address)
                                if not b.startswith("127.") and not b.startswith("169.254.") and b not in targets:
                                    targets.append(b)
                            except Exception:
                                pass
                    elif not val.startswith("127.") and not val.startswith("169.254."):
                        ips_in_block.append(val)
            else:
                out = subprocess.check_output(["ifconfig"], text=True, timeout=1.5, stderr=subprocess.DEVNULL)
                for m in re.finditer(r"\bbroadcast\s+(\d+\.\d+\.\d+\.\d+)", out):
                    ip = m.group(1)
                    if not ip.startswith("127.") and ip not in targets:
                        targets.append(ip)
        except Exception:
            pass

        for fallback in ("192.168.7.255", "192.168.200.255", "192.168.43.255", "255.255.255.255"):
            if fallback not in targets:
                targets.append(fallback)
        with self._lock:
            self._bcast_targets = targets

    def _get_broadcast_targets(self, now: float) -> List[str]:
        """立即返回缓存的广播目标列表，必要时异步触发后台网卡刷新，避免阻塞 _rx_loop。"""
        if now - self._bcast_cache_ts >= 15.0:
            self._bcast_cache_ts = now
            if not (self._bcast_refresh_thread and self._bcast_refresh_thread.is_alive()):
                self._bcast_refresh_thread = threading.Thread(
                    target=self._refresh_broadcast_targets_async,
                    name="BcastRefresh",
                    daemon=True,
                )
                self._bcast_refresh_thread.start()
        with self._lock:
            targets = list(self._bcast_targets)
        for b in reversed(self._compute_fleet_broadcast_targets()):
            if b not in targets:
                targets.insert(0, b)
        return targets

    def _send_broadcast_ping(self, boat_id: str, agent_port: int, now: float) -> None:
        if not self._sock:
            return
        raw = json.dumps(
            {"cmd": "ping", "ping_ts": now, "boat_id": boat_id, "ts": now},
            separators=(",", ":"),
        ).encode("utf-8")
        for bcast_ip in self._get_broadcast_targets(now):
            try:
                self._sock.sendto(raw, (bcast_ip, int(agent_port)))
            except OSError:
                pass

    def _rx_loop(self) -> None:
        while not self._stop_evt.is_set() and self._sock is not None:
            now = time.time()
            if now - self._last_ping_sent >= 0.5:
                self._last_ping_sent = now
                do_bcast = (now - self._last_bcast_ping_sent) >= 1.5
                if do_bcast:
                    self._last_bcast_ping_sent = now
                for bid, st in list(self._states.items()):
                    if st.source_mode in ("real", "hitl"):
                        self._send_udp(bid, {"cmd": "ping", "ping_ts": now})
                        # 离线船自动发子网广播 ping：即使 Mac 与船只 IP 同时经 DHCP 漂移，也能 <=1.5s 零配置自动重连
                        if do_bcast and (st.last_rx_ts <= 0.0 or (now - st.last_rx_ts) > self.link_timeout_s):
                            self._send_broadcast_ping(bid, st.agent_port, now)
            try:
                data, addr = self._sock.recvfrom(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._receive(json.loads(data), addr)
            except (ValueError, TypeError, OverflowError, RecursionError):
                continue

    def _receive(self, msg, addr):
        if not isinstance(msg, dict) or msg.get("type") not in ("pong", "telem"):
            return
        bid = str(msg.get("boat_id", ""))
        with self._lock:
            st = self._states.get(bid)
            if not st or st.source_mode not in ("real", "hitl"):
                return
            rx_now = time.time()
            port = int(msg.get("agent_port", st.agent_port))
            if not 1 <= port <= 65535:
                return
            pts = float(msg.get("ping_ts", 0))
            if msg["type"] == "telem":
                # 整包解码成功才更新在线时间与地址。坏包不能让旧定位续期。
                for key in ("speed_mps", "battery_v", "hdop", "lat", "lon", "heading_deg"):
                    if not math.isfinite(float(msg.get(key, 0))):
                        return
                if not isinstance(msg.get("armed"), bool) or not isinstance(msg.get("mode"), str):
                    return
                candidate = replace(st, rc_ch5=0, rc_ch6=0, battery_v=0)
                self._apply_rx_telemetry(bid, candidate, msg)
                candidate.connected = True
                candidate.last_rx_ts = rx_now
                candidate.link_age_s = 0.0
                candidate.host, candidate.agent_port = addr[0], port
                vars(st).update(vars(candidate))
                self._endpoints[bid] = (addr[0], port)
                self._rx_timestamps[bid].append(rx_now)
            rtt = (rx_now - pts) * 1000
            if 0 <= rtt <= 5000 and pts > self._last_seen_ping_ts.get(bid, 0):
                self._last_seen_ping_ts[bid] = pts
                st.rtt_ms = round((st.rtt_ms + rtt) / 2 if st.rtt_ms > 0 else rtt, 1)

    @staticmethod
    def _read_health(st: BoatState, msg: Dict[str, Any]) -> None:
        st.fc_connected = msg.get("fc_connected") is True
        st.fc_mode = str(msg.get("fc_mode", msg.get("mode", ""))).upper()
        st.hold_ack = str(msg.get("hold_ack", ""))
        speed = msg.get("sent_speed_mps")
        st.ack_speed_mps = float(speed) if isinstance(speed, (int, float)) and 0 <= speed <= 3 else None
        for name in ("fc_age_s", "gps_age_s", "heading_age_s"):
            age = float(msg.get(name, 999.0))
            setattr(st, name, age if math.isfinite(age) and age >= 0 else 999.0)

    def _apply_rx_telemetry(self, bid: str, st: BoatState, msg: Dict[str, Any]) -> None:
        self._read_health(st, msg)
        st.armed = bool(msg.get("armed", st.armed))
        st.mode = str(msg.get("mode", st.mode)).upper()
        st.rc_ch1 = int(msg.get("rc_ch1", st.rc_ch1))
        st.rc_ch3 = int(msg.get("rc_ch3", st.rc_ch3))
        st.rc_ch5 = int(msg.get("rc_ch5", st.rc_ch5))
        st.rc_ch6 = int(msg.get("rc_ch6", st.rc_ch6))
        st.rc_takeover = st.mode in self._manual_modes
        lat = float(msg.get("lat", st.lat))
        lon = float(msg.get("lon", st.lon))
        gps_updated = False
        prev_e, prev_n = st.east_m, st.north_m
        prev_g_ts = self._gps_last_ts.get(bid, 0.0)
        if not (0.1 < abs(lat) <= 90 and 0.1 < abs(lon) <= 180) or "lat" not in msg or "lon" not in msg:
            st.gps_age_s = 999.0
        else:
            new_e, new_n = latlon_to_enu(lat, lon, self.origin_lat, self.origin_lon)
            now_g = float(msg.get("gps_stamp_s", 0.0))
            if not (math.isfinite(now_g) and now_g > 1e6):
                now_g = time.time()
            dt_g = now_g - prev_g_ts if prev_g_ts > 0.0 else 0.0
            jump = math.hypot(new_e - st.east_m, new_n - st.north_m)
            # 抗 GPS 多径单帧野点毛刺：0.65s 内突变 > 6.5m 时最多连续过滤 3 帧防误触围栏急停
            if (
                prev_g_ts > 0.0
                and 0.0 <= dt_g < 0.65
                and jump > 6.5
                and self._gps_glitch_cnt.get(bid, 0) < 3
            ):
                self._gps_glitch_cnt[bid] = self._gps_glitch_cnt.get(bid, 0) + 1
            else:
                self._gps_glitch_cnt[bid] = 0
                self._gps_last_ts[bid] = now_g
                st.lat = lat
                st.lon = lon
                st.east_m, st.north_m = new_e, new_n
                st.gps_stamp_s = now_g
                if "gps_seq" in msg:
                    st.gps_seq = int(msg["gps_seq"])
                else:
                    st.gps_seq += 1
                gps_updated = True
        if "heading_deg" not in msg or not math.isfinite(float(msg["heading_deg"])):
            st.heading_age_s = 999.0
        else:
            st.heading_deg = float(msg["heading_deg"]) % 360.0
            st.yaw_rad = compass_deg_to_enu_yaw(st.heading_deg)
        st.speed_mps = float(msg.get("speed_mps", st.speed_mps))
        if "imu_r_radps" in msg and math.isfinite(float(msg["imu_r_radps"])):
            st.imu_r_radps = float(msg["imu_r_radps"])
            st.yaw_rate_dps = math.degrees(st.imu_r_radps)
        # CRITICAL FIX: Preserve true earth-frame ground velocity (never overwrite lateral crabbing with bow heading!)
        if msg.get("vel_valid") is True and "vx_enu_mps" in msg and "vy_enu_mps" in msg:
            vxe, vyn = float(msg["vx_enu_mps"]), float(msg["vy_enu_mps"])
            if math.isfinite(vxe) and math.isfinite(vyn):
                st.vx_mps = vxe
                st.vy_mps = vyn
                st.speed_mps = math.hypot(vxe, vyn)
                st.vel_enu_valid = True
        elif gps_updated and prev_g_ts > 0.0 and 0.04 <= (st.gps_stamp_s - prev_g_ts) <= 1.2:
            dt_fix = st.gps_stamp_s - prev_g_ts
            fd_e = clamp((st.east_m - prev_e) / dt_fix, -2.5, 2.5)
            fd_n = clamp((st.north_m - prev_n) / dt_fix, -2.5, 2.5)
            st.vx_mps = 0.55 * st.vx_mps + 0.45 * fd_e
            st.vy_mps = 0.55 * st.vy_mps + 0.45 * fd_n
            st.vel_enu_valid = True
        else:
            st.vel_enu_valid = False
            st.vx_mps = st.speed_mps * math.cos(st.yaw_rad)
            st.vy_mps = st.speed_mps * math.sin(st.yaw_rad)
        st.gps_fix = int(msg.get("gps_fix", 0))
        st.satellites = int(msg.get("satellites", st.satellites))
        if "hdop" in msg:
            st.hdop = round(float(msg["hdop"]), 2)
        st.battery_v = float(msg.get("battery_v", st.battery_v))
        rc_out = msg.get("rc_out")
        if isinstance(rc_out, list) and len(rc_out) >= 2:
            st.pwm_left = int(rc_out[0])
            # 实船电机接线为 SERVO1=73(左, rc_out[0]) 与 SERVO3=74(右, rc_out[2])，SERVO2=0
            if len(rc_out) >= 3 and int(rc_out[1]) == 0 and int(rc_out[2]) > 0:
                st.pwm_right = int(rc_out[2])
            else:
                st.pwm_right = int(rc_out[1])

    def _virtual_loop(self) -> None:
        dt = 0.05
        while not self._stop_evt.is_set():
            t0 = time.time()
            with self._lock:
                now = time.time()
                self._wave_t += dt
                for vb in list(self._virtual_boats.values()):
                    st = vb.state
                    st.last_rx_ts = now
                    lc, rc = 0.0, 0.0
                    if vb.cmd_type == "goto" and (now - vb.cmd_ts) < 2.5 and st.armed:
                        lc, rc = vb.model.compute_guided_thrusters(
                            vb.phys, vb.target_e, vb.target_n, vb.target_speed, vb.target_yaw, dt
                        )
                    vb.model.step(vb.phys, lc, rc, self.hydro_env, self._wave_t, dt)
                    p = vb.phys
                    st.east_m, st.north_m, st.heave_m = p.e, p.n, p.z
                    st.roll_deg, st.pitch_deg = math.degrees(p.roll), math.degrees(p.pitch)
                    st.yaw_rad = p.yaw
                    st.heading_deg = enu_yaw_to_compass_deg(p.yaw)
                    st.vx_mps = p.u * math.cos(p.yaw) - p.v * math.sin(p.yaw)
                    st.vy_mps = p.u * math.sin(p.yaw) + p.v * math.cos(p.yaw)
                    st.speed_mps = math.hypot(st.vx_mps, st.vy_mps)
                    st.pwm_left, st.pwm_right = p.pwm_left, p.pwm_right
                    st.lat, st.lon = enu_to_latlon(st.east_m, st.north_m, self.origin_lat, self.origin_lon)
            el = time.time() - t0
            if el < dt:
                time.sleep(dt - el)


class HitlFleetLink(RealFleetLink):
    """
    最真实、最稳妥的四船硬件在环 (HITL + 6-DOF 3D 水动力学联合仿真):
      - 通信、遥控器 (CH1/CH3/CH5/CH6)、飞控模式/解锁状态、看门狗 100% 走 4 艘真实 Jetson + Pixhawk + 5GHz Wi-Fi！
      - 室内拔掉电调动力电（螺旋桨物理断电），由本类中的 Fossen 6-DOF 3D 水动力学引擎实时积分船体位姿与波浪摇晃！
      - 当物理遥控器切到 STEERING/ACRO 且 CH6 解锁时，直接用真实物理遥控摇杆 (CH1/CH3) 在 3D 湖面开船示教电子围栏；
      - 当切到 GUIDED 且解锁时，上位机真实通过 5GHz Wi-Fi 向 4 条真船下发 goto_global + DO_CHANGE_SPEED，并同步驱动 6-DOF 虚拟船体！
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.hydro_env = HydroEnvironment(wave_height_m=0.03, wavelength_m=7.5, wave_dir_deg=55.0, wind_speed_mps=0.6)
        self._hitl_boats: Dict[str, _HydroBoatSim] = {}
        default_pos = {
            "usv0": (3.75, 0.0, 0.37),
            "usv1": (1.875, 1.083, -0.29),
            "usv2": (1.875, -1.083, -0.15),
            "usv3": (23.0, 0.0, math.pi),
        }
        with self._lock:
            self._virtual_boats.clear()
            for bid, st in self._states.items():
                st.source_mode = "hitl"
                st.connected = False
                st.armed = False
                st.mode = "HOLD"
                e0, n0, y0 = default_pos.get(bid, (0.0, 0.0, 0.0))
                st.east_m, st.north_m, st.yaw_rad = e0, n0, y0
                st.heading_deg = enu_yaw_to_compass_deg(y0)
                st.lat, st.lon = enu_to_latlon(e0, n0, self.origin_lat, self.origin_lon)
                st.gps_fix = 5  # 室内 HITL 使用 6-DOF 仿真 GPS
                st.satellites = 18
                st.hdop = 0.7
                self._hitl_boats[bid] = _HydroBoatSim(st)

    def run_mode(self) -> str:
        return "hitl"

    def get_wave_clock(self) -> float:
        return round(self._wave_t, 3)

    def get_hydro_env(self) -> Dict[str, Any]:
        with self._lock:
            d = self.hydro_env.to_dict()
            d["wave_t"] = round(self._wave_t, 3)
            return d

    def set_hydro_env(self, updates: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
        with self._lock:
            preset = updates.get("sea_state") or updates.get("preset")
            if preset and str(preset) in SEA_STATE_PRESETS:
                for k, v in SEA_STATE_PRESETS[str(preset)].items():
                    setattr(self.hydro_env, k, float(v))
            for k in ("wave_height_m", "wavelength_m", "wave_dir_deg", "wind_speed_mps", "wind_dir_deg", "current_e_mps", "current_n_mps"):
                if k in updates and updates[k] is not None:
                    setattr(self.hydro_env, k, float(updates[k]))
            return True, self.get_hydro_env(), "HITL 3D 水动力学海况参数已实时更新"

    def _apply_rx_telemetry(self, bid: str, st: BoatState, msg: Dict[str, Any]) -> None:
        """HITL 模式：采用真船的 armed/RC通道/电池/链路质量；室内无 GPS 时飞控拒切 GUIDED，自动按真实物理 CH5 档位映射。"""
        st.armed = bool(msg.get("armed", st.armed))
        self._read_health(st, msg)
        raw_mode = str(msg.get("mode", st.mode)).upper()
        st.rc_ch1 = int(msg.get("rc_ch1", st.rc_ch1))
        st.rc_ch3 = int(msg.get("rc_ch3", st.rc_ch3))
        st.rc_ch5 = int(msg.get("rc_ch5", st.rc_ch5))
        st.rc_ch6 = int(msg.get("rc_ch6", st.rc_ch6))
        # 仅在 --hitl 室内无 GPS 场景下：若真飞控因缺 3D GPS 拒进 GUIDED，则严格按真实物理 CH5/CH6 拨杆映射模式
        if raw_mode == "GUIDED":
            st.mode = "GUIDED"
        elif st.rc_ch5 >= 1750 and st.rc_ch6 <= 1250 and st.armed:
            st.mode = "GUIDED"
        elif 1300 <= st.rc_ch5 < 1750:
            st.mode = "STEERING"
        elif 800 <= st.rc_ch5 < 1300:
            st.mode = "ACRO"
        else:
            st.mode = raw_mode
        st.rc_takeover = st.mode in self._manual_modes
        st.battery_v = float(msg.get("battery_v", st.battery_v))
        st.gps_fix = 5
        st.satellites = 18
        st.hdop = 0.7
        hb = self._hitl_boats.get(bid)
        if hb:
            rc_out = msg.get("rc_out")
            if isinstance(rc_out, list) and len(rc_out) >= 2:
                hb.fc_rc_out = [int(v) for v in rc_out[:4]]

    def send_goto(
        self, boat_id: str, target_e: float, target_n: float, speed_mps: float, yaw_rad: float
    ) -> None:
        with self._lock:
            hb = self._hitl_boats.get(boat_id)
            st = self._states.get(boat_id)
            if not hb or not st or not st.connected or not st.armed or st.mode != "GUIDED":
                return
            hb.cmd_type = "goto"
            hb.target_e = float(target_e)
            hb.target_n = float(target_n)
            hb.target_speed = float(speed_mps)
            hb.target_yaw = float(yaw_rad)
            hb.cmd_ts = time.time()
            lat, lon = enu_to_latlon(target_e, target_n, self.origin_lat, self.origin_lon)
        # 同步真实通过 5GHz Wi-Fi 发给真船 Jetson + Pixhawk（测试全链路通信与看门狗！）
        self._send_udp(
            boat_id,
            {
                "cmd": "goto_global",
                "lat": lat,
                "lon": lon,
                "speed_mps": round(float(speed_mps), 3),
                "heading_deg": round(enu_yaw_to_compass_deg(yaw_rad), 2),
            },
        )

    def send_hold(self, boat_id: str, command_id: str = "") -> None:
        with self._lock:
            hb = self._hitl_boats.get(boat_id)
            if hb:
                hb.cmd_type = "hold"
                hb.target_speed = 0.0
                hb.model.reset_controller()
        self._send_udp(boat_id, {"cmd": "hold", "command_id": command_id or self.next_command_id()})

    def sim_teleport(self, positions: Dict[str, Tuple[float, float, float]]) -> Tuple[bool, str]:
        with self._lock:
            for bid, (e, n, yaw) in positions.items():
                hb = self._hitl_boats.get(bid)
                if not hb:
                    continue
                hb.phys = USV6DOFState(e=float(e), n=float(n), yaw=wrap_angle_rad(float(yaw)))
                hb.model.reset_controller()
                hb.state.east_m, hb.state.north_m, hb.state.yaw_rad = hb.phys.e, hb.phys.n, hb.phys.yaw
                hb.state.heading_deg = enu_yaw_to_compass_deg(hb.phys.yaw)
                hb.state.lat, hb.state.lon = enu_to_latlon(e, n, self.origin_lat, self.origin_lon)
                hb.cmd_type = "hold"
            return True, "已复位 HITL 虚拟湖面船位"

    def _virtual_loop(self) -> None:
        dt = 0.05
        while not self._stop_evt.is_set():
            t0 = time.time()
            with self._lock:
                now = time.time()
                self._wave_t += dt
                for bid, hb in self._hitl_boats.items():
                    st = hb.state
                    lc, rc = 0.0, 0.0
                    if st.connected and st.armed:
                        if st.mode in ("STEERING", "ACRO", "MANUAL"):
                            # 直接读取真实物理遥控器摇杆 CH3(油门) 与 CH1(转向) 驱动 6-DOF 虚拟船体
                            thr = FossenUSV6DOF.pwm_to_norm(st.rc_ch3)
                            steer = FossenUSV6DOF.pwm_to_norm(st.rc_ch1)
                            lc = clamp(thr + steer * 0.75, -1.0, 1.0)
                            rc = clamp(thr - steer * 0.75, -1.0, 1.0)
                        elif st.mode == "GUIDED" and hb.cmd_type == "goto" and (now - hb.cmd_ts) < 2.5:
                            lc, rc = hb.model.compute_guided_thrusters(
                                hb.phys, hb.target_e, hb.target_n, hb.target_speed, hb.target_yaw, dt
                            )
                    hb.model.step(hb.phys, lc, rc, self.hydro_env, self._wave_t, dt)
                    p = hb.phys
                    st.east_m, st.north_m, st.heave_m = p.e, p.n, p.z
                    st.roll_deg, st.pitch_deg = math.degrees(p.roll), math.degrees(p.pitch)
                    st.yaw_rad = p.yaw
                    st.heading_deg = enu_yaw_to_compass_deg(p.yaw)
                    st.sway_mps = p.v
                    st.yaw_rate_dps = math.degrees(p.r)
                    st.vx_mps = p.u * math.cos(p.yaw) - p.v * math.sin(p.yaw)
                    st.vy_mps = p.u * math.sin(p.yaw) + p.v * math.cos(p.yaw)
                    st.speed_mps = math.hypot(st.vx_mps, st.vy_mps)
                    st.pwm_left, st.pwm_right = p.pwm_left, p.pwm_right
                    st.lat, st.lon = enu_to_latlon(st.east_m, st.north_m, self.origin_lat, self.origin_lon)
            el = time.time() - t0
            if el < dt:
                time.sleep(dt - el)
