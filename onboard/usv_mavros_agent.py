#!/usr/bin/env python3
"""
实船机载 ROS 1 Noetic (MAVROS) 编队执行代理节点 (兼容 Python 3.8 / Ubuntu 20.04)。

核心安全与性能特性:
  1. 分布式运行：每艘船本地连接各自的 usv-mavros.service，避免跨 Wi-Fi ROS Master 断链卡死；
  2. 期望航速同步：通过节流式 MAV_CMD_DO_CHANGE_SPEED (cmd=178, <=2Hz) 同步编队各船差异化期望航速；
  3. 真实 GPS 遥测：订阅 /mavros/gpsstatus/gps1/raw 与 /mavros/global_position/raw/satellites，
     上报精确 fix_type (0..6)、卫星数与 HDOP；
  4. 独立控制看门狗：ping 仅回传即时 pong 测真实 RTT，绝不刷新控制看门狗 last_goto_ts；
     GUIDED 下超过 watchdog_s (默认 2.0s) 未收到 goto_global 立即本地切 HOLD；
  5. 物理遥控最高优先级：CH6 中/下档 (>1250) 或 CH5 拨离 GUIDED 立即停发目标点；
  6. 上位机 IP 自动发现：收到上位机任意包自动学习其 IP，失联 >3s 自动局域网广播发现，Mac 换 IP 免重配。
"""
import argparse
import json
import math
import socket
import threading
import time

try:
    import rospy
    from geometry_msgs.msg import TwistStamped
    from mavros_msgs.msg import GlobalPositionTarget, PositionTarget, RCIn, RCOut, State
    from mavros_msgs.srv import CommandBool, CommandLong, SetMode
    from sensor_msgs.msg import BatteryState, Imu, NavSatFix
    from std_msgs.msg import Float64, UInt32
except ImportError as exc:
    raise SystemExit(
        "缺少 ROS1 / MAVROS Python 依赖，请在已 source /opt/ros/noetic/setup.bash 的船载终端运行: {}".format(exc)
    )

try:
    from mavros_msgs.msg import GPSRAW
except ImportError:
    GPSRAW = None


class USVMavrosAgent:
    def __init__(self, boat_id, gcs_host, gcs_port, listen_port, watchdog_s=3.5):
        self.boat_id = str(boat_id)
        self.gcs_host = str(gcs_host)
        self.gcs_port = int(gcs_port)
        self.gcs_addr = (self.gcs_host, self.gcs_port)
        self.listen_port = int(listen_port)
        self.watchdog_s = float(watchdog_s)

        self._lock = threading.RLock()
        self.last_command_id = 0
        self.rc_ts = self.battery_ts = 0.0
        self.hold_pending = False
        self._hold_worker = self._speed_worker = None
        self._last_hold_attempt = -1.0
        self.hold_ack = ""
        self.fc_ts = self.gps_ts = self.heading_ts = self.fix_ts = 0.0
        self.fc_connected = False
        self.armed = False
        self.mode = "HOLD"
        self.lat = 0.0
        self.lon = 0.0
        self.gps_fix = 0
        self.satellites = 0
        self.hdop = 99.9
        self.heading_deg = 0.0
        self.speed_mps = 0.0
        self.vx_enu_mps = 0.0
        self.vy_enu_mps = 0.0
        self.vel_enu_ts = 0.0
        self.gps_stamp_s = 0.0
        self.gps_seq = 0
        self.imu_r_radps = 0.0
        self.imu_ts = 0.0
        self.battery_v = 0.0
        self.rc_ch1 = 1500
        self.rc_ch3 = 1500
        self.rc_ch5 = 1501
        self.rc_ch6 = 1951
        self.rc_out = [1500, 1500, 1500, 1500]

        # 控制看门狗与通信活跃时间分离：ping 不会误续命控制看门狗！
        self.last_gcs_rx_ts = 0.0
        self.last_goto_ts = 0.0
        self.last_ping_ts = 0.0
        self.active_goto = None  # dict: lat, lon, speed_mps, heading_deg
        self.watchdog_triggered = False

        # 航速同步节流状态与 GUIDED 空闲原地锚定（防止 cwkj 飞控切 GUIDED 初始 target_loc=(0,0) 自走）
        self._last_sent_speed = -1.0
        self._last_speed_cmd_ts = 0.0
        self._last_bcast_ts = 0.0
        self._last_anchor_ts = 0.0

        # UDP Socket (开启广播以支持 Mac DHCP 换 IP 自动发现)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except OSError:
            pass
        self.sock.bind(("0.0.0.0", self.listen_port))
        self.sock.settimeout(0.2)

        # ROS Subscribers
        rospy.Subscriber("/mavros/state", State, self._cb_state, queue_size=5)
        rospy.Subscriber("/mavros/global_position/global", NavSatFix, self._cb_gps, queue_size=5)
        rospy.Subscriber("/mavros/global_position/raw/satellites", UInt32, self._cb_sats, queue_size=5)
        if GPSRAW is not None:
            rospy.Subscriber("/mavros/gpsstatus/gps1/raw", GPSRAW, self._cb_gpsraw, queue_size=5)
        rospy.Subscriber("/mavros/global_position/compass_hdg", Float64, self._cb_hdg, queue_size=5)
        rospy.Subscriber("/mavros/local_position/velocity_body", TwistStamped, self._cb_vel, queue_size=5)
        rospy.Subscriber("/mavros/global_position/raw/gps_vel", TwistStamped, self._cb_gps_vel, queue_size=5)
        rospy.Subscriber("/mavros/imu/data", Imu, self._cb_imu, queue_size=5)
        rospy.Subscriber("/mavros/rc/in", RCIn, self._cb_rc, queue_size=5)
        rospy.Subscriber("/mavros/rc/out", RCOut, self._cb_rc_out, queue_size=5)
        rospy.Subscriber("/mavros/battery", BatteryState, self._cb_bat, queue_size=5)

        # ROS Publishers & Services
        self.pub_raw_global = rospy.Publisher(
            "/mavros/setpoint_raw/global", GlobalPositionTarget, queue_size=5
        )
        self.pub_raw_local = rospy.Publisher(
            "/mavros/setpoint_raw/local", PositionTarget, queue_size=5
        )
        self.srv_arm = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)
        self.srv_mode = rospy.ServiceProxy("/mavros/set_mode", SetMode)
        self.srv_cmd_long = rospy.ServiceProxy("/mavros/cmd/command", CommandLong)

        self._rx_thread = threading.Thread(target=self._udp_rx_loop, daemon=True)
        self._rx_thread.start()
        rospy.loginfo(
            "[%s] USV MAVROS Agent v3 started: listen=:%d -> GCS %s:%d (auto-discovery ON)",
            self.boat_id,
            self.listen_port,
            self.gcs_addr[0],
            self.gcs_addr[1],
        )

    def _cb_state(self, msg):
        with self._lock:
            self.fc_ts = time.monotonic()
            self.fc_connected = bool(msg.connected)
            self.armed = bool(msg.armed)
            prev_mode = self.mode
            self.mode = str(msg.mode or "UNKNOWN").upper()
            if self.mode == "GUIDED" and prev_mode != "GUIDED":
                self._last_anchor_ts = 0.0
            if self.fc_connected and (self.mode != "GUIDED" or not self.armed):
                self.hold_pending = False
                self.active_goto = None
                self._last_sent_speed = -1.0

    def _cb_gps(self, msg):
        with self._lock:
            lat, lon = float(msg.latitude), float(msg.longitude)
            if msg.status.status < 0 or not (abs(lat) <= 90 and abs(lon) <= 180):
                self.gps_fix = 0
                self.gps_ts = 0.0
                return
            self.lat, self.lon = lat, lon
            self.gps_ts = time.monotonic()
            stamp = msg.header.stamp.to_sec() if hasattr(msg, "header") and msg.header.stamp else 0.0
            self.gps_stamp_s = float(stamp) if stamp > 0.0 else time.time()
            self.gps_seq += 1
            # NavSatFix 有效只代表有位置，3D 定位等级由 GPSRAW 单独提供。

    def _cb_sats(self, msg):
        with self._lock:
            self.satellites = int(msg.data)

    def _cb_gpsraw(self, msg):
        with self._lock:
            self.fix_ts = time.monotonic()
            self.gps_fix = int(msg.fix_type)
            self.satellites = int(msg.satellites_visible)
            if msg.eph > 0 and msg.eph < 65535:
                self.hdop = round(float(msg.eph) / 100.0, 2)

    def _cb_hdg(self, msg):
        with self._lock:
            if math.isfinite(msg.data):
                self.heading_deg = float(msg.data) % 360.0
                self.heading_ts = time.monotonic()

    def _cb_vel(self, msg):
        with self._lock:
            vx = float(msg.twist.linear.x)
            vy = float(msg.twist.linear.y)
            if math.isfinite(vx) and math.isfinite(vy):
                self.speed_mps = math.hypot(vx, vy)

    def _cb_gps_vel(self, msg):
        """True earth-frame ENU ground velocity from GPS (preserves lateral crabbing/drift!)."""
        with self._lock:
            vx = float(msg.twist.linear.x)
            vy = float(msg.twist.linear.y)
            if math.isfinite(vx) and math.isfinite(vy):
                self.vx_enu_mps = vx
                self.vy_enu_mps = vy
                self.vel_enu_ts = time.monotonic()
                self.speed_mps = math.hypot(vx, vy)

    def _cb_imu(self, msg):
        """Flight-controller IMU yaw rate r (rad/s) for Munk sway/drift diagnostics."""
        with self._lock:
            rz = float(msg.angular_velocity.z)
            if math.isfinite(rz):
                self.imu_r_radps = rz
                self.imu_ts = time.monotonic()

    def _cb_rc(self, msg):
        ch = list(msg.channels)
        with self._lock:
            if len(ch) >= 1 and ch[0] > 0:
                self.rc_ch1 = int(ch[0])
            if len(ch) >= 3 and ch[2] > 0:
                self.rc_ch3 = int(ch[2])
            if len(ch) >= 6 and all(800 <= v <= 2200 for v in ch[4:6]):
                self.rc_ch5, self.rc_ch6 = map(int, ch[4:6])
                self.rc_ts = time.monotonic()
            else:
                self.rc_ts = 0.0
                self.rc_ch5 = self.rc_ch6 = 0

    def _cb_rc_out(self, msg):
        ch = list(msg.channels)
        if ch:
            with self._lock:
                self.rc_out = [int(v) for v in ch[:4]]

    def _cb_bat(self, msg):
        with self._lock:
            if math.isfinite(msg.voltage) and msg.voltage > 0.1:
                self.battery_ts = time.monotonic()
                self.battery_v = float(msg.voltage)

    def _try_set_mode(self, mode_name):
        try:
            self.srv_mode(custom_mode=str(mode_name))
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "[%s] set_mode(%s) failed: %s", self.boat_id, mode_name, exc)

    def _try_arm(self, value):
        try:
            self.srv_arm(value=bool(value))
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "[%s] arm(%s) failed: %s", self.boat_id, value, exc)

    def _try_change_speed_async(self, speed_mps):
        """异步下发 MAV_CMD_DO_CHANGE_SPEED (178)，绝不阻塞 10Hz 位置发布循环；仅 ACK 成功后缓存已生效航速。"""
        spd = max(0.2, min(3.0, float(speed_mps)))

        def _worker():
            try:
                # MAV_CMD_DO_CHANGE_SPEED = 178, param1=1(Ground Speed), param2=speed(m/s), param3=-1(throttle no change)
                resp = self.srv_cmd_long(
                    broadcast=False,
                    command=178,
                    confirmation=0,
                    param1=1.0,
                    param2=spd,
                    param3=-1.0,
                    param4=0.0,
                    param5=0.0,
                    param6=0.0,
                    param7=0.0,
                )
                if getattr(resp, "success", False):
                    with self._lock:
                        self._last_sent_speed = spd
                else:
                    rospy.logwarn_throttle(
                        3.0,
                        "[%s] DO_CHANGE_SPEED(%.2f) rejected (result=%s)",
                        self.boat_id,
                        spd,
                        getattr(resp, "result", "unknown"),
                    )
            except Exception as exc:
                rospy.logwarn_throttle(3.0, "[%s] DO_CHANGE_SPEED(%.2f) failed: %s", self.boat_id, spd, exc)

        self._speed_worker = threading.Thread(target=_worker, daemon=True)
        self._speed_worker.start()

    def _accept_command(self, msg):
        """同一 HOLD 可重发。旧航点和重复航点不得续期看门狗。"""
        try:
            seq = int(msg.get("command_id", 0))
        except (ValueError, TypeError, OverflowError):
            return False
        if msg["cmd"] == "hold":
            if seq and seq < self.last_command_id:
                return False
            self.hold_ack = str(seq)
        elif seq <= self.last_command_id:
            return False
        self.last_command_id = max(self.last_command_id, seq)
        return True

    def _navigation_ready(self, tick):
        # /mavros/state 仅 1Hz 刷新，给 fc_ts 2.5s 宽限避免漏 1 帧误触发 HOLD；高频传感器保持 2.0s
        fast_oldest = min(self.rc_ts, self.gps_ts, self.fix_ts, self.heading_ts)
        return (self.fc_ts > 0 and tick - self.fc_ts <= 2.5
                and fast_oldest > 0 and tick - fast_oldest <= 2.0
                and self.fc_connected and self.armed
                and self.gps_fix >= 3 and self.mode == "GUIDED" and not self.hold_pending
                and 1750 <= self.rc_ch5 <= 2200 and 800 <= self.rc_ch6 <= 1250)

    def _request_hold(self):
        self.active_goto = None
        self._last_sent_speed = -1.0
        self.hold_pending = self.mode == "GUIDED" and self.armed

    def _publish_idle_anchor(self, tick):
        """GUIDED 待命无任务时发送零速零转向指令 (vx=0, yaw_rate=0)，清除残留航点并保持停桨静止。"""
        if tick - self._last_anchor_ts < 0.5:
            return
        if not self.fc_connected:
            return
        self._last_anchor_ts = tick
        msg = PositionTarget()
        msg.header.stamp = rospy.Time.now()
        msg.coordinate_frame = PositionTarget.FRAME_BODY_NED
        msg.type_mask = (
            PositionTarget.IGNORE_PX
            | PositionTarget.IGNORE_PY
            | PositionTarget.IGNORE_PZ
            | PositionTarget.IGNORE_AFX
            | PositionTarget.IGNORE_AFY
            | PositionTarget.IGNORE_AFZ
            | PositionTarget.IGNORE_YAW
        )
        msg.velocity.x = 0.0
        msg.velocity.y = 0.0
        msg.velocity.z = 0.0
        msg.yaw_rate = 0.0
        self.pub_raw_local.publish(msg)

    def _control_tick(self, tick):
        rc_valid = self.rc_ts > 0 and tick - self.rc_ts <= 2.0
        rc_in_guided = rc_valid and 1750 <= self.rc_ch5 <= 2200
        # 操作员已将物理遥控 CH5 拨离 GUIDED（例如切中档 LOITER 或下档 ACRO），立即取消在途 HOLD 请求，避免抢走接管
        if self.hold_pending and rc_valid and not rc_in_guided:
            self.hold_pending = False

        if self.active_goto is not None:
            if tick - self.last_goto_ts > self.watchdog_s or not self._navigation_ready(tick):
                self.watchdog_triggered = True
                self._request_hold()
                if rc_valid and not rc_in_guided:
                    self.hold_pending = False
                rospy.logwarn("[%s] Control expired or navigation unavailable", self.boat_id)
            else:
                self._publish_setpoint(self.active_goto, tick)

        # 无有效航点（包括 hold_pending 等待飞控确认 HOLD 期间）持续发送零速零转向，封死停船空窗期
        if self.active_goto is None and self.mode == "GUIDED" and (not rc_valid or rc_in_guided):
            self._publish_idle_anchor(tick)

        # 服务调用可能阻塞。只允许一个在途请求，避免影响遥测和遥控回调。
        if (self.hold_pending and self.fc_connected and self.mode == "GUIDED"
                and (not rc_valid or rc_in_guided)
                and tick - self._last_hold_attempt >= 0.4
                and not (self._hold_worker and self._hold_worker.is_alive())):
            self._last_hold_attempt = tick
            self._hold_worker = threading.Thread(target=self._try_set_mode, args=("HOLD",), daemon=True)
            self._hold_worker.start()

    def _receive(self, msg, addr):
        if not isinstance(msg, dict) or msg.get("boat_id") != self.boat_id:
            return
        cmd = msg.get("cmd")
        if cmd == "set_mode" and msg.get("mode") == "HOLD":
            msg = dict(msg, cmd="hold")
            cmd = "hold"
        disarm = cmd == "arm" and msg.get("value") is False
        if cmd == "goto_global":
            target = {k: float(msg[k]) for k in ("lat", "lon", "speed_mps", "heading_deg")}
            if (not all(map(math.isfinite, target.values())) or abs(target["lat"]) > 90
                    or abs(target["lon"]) > 180 or not 0 <= target["speed_mps"] <= 3):
                return
        elif cmd == "ping":
            pts = float(msg["ping_ts"])
            if not math.isfinite(pts):
                return
        elif cmd != "hold" and not disarm:
            return
        with self._lock:
            tick = time.monotonic()
            if cmd != "ping" and not self._accept_command(msg):
                return
            self.last_gcs_rx_ts = tick
            self.gcs_addr = (addr[0], self.gcs_port)
            if cmd == "goto_global":
                if self._navigation_ready(tick):
                    self.last_goto_ts = tick
                    self.watchdog_triggered = False
                    self.active_goto = target
            elif cmd == "hold" or disarm:
                self._request_hold()
        if disarm:
            self._try_arm(False)
        elif cmd == "ping":
            pong = {"type": "pong", "boat_id": self.boat_id, "ping_ts": pts, "agent_port": self.listen_port}
            self.sock.sendto(json.dumps(pong).encode(), (addr[0], self.gcs_port))

    def _udp_rx_loop(self):
        while not rospy.is_shutdown():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._receive(json.loads(data), addr)
            except (KeyError, ValueError, TypeError, OverflowError, RecursionError, OSError):
                continue

    def _publish_setpoint(self, sp, now):
        spd = float(sp.get("speed_mps", 1.15))
        # 显式零速指令（例如集结已到位等待其余船）：转零速停桨，避免发短距 GlobalPositionTarget 绕点打转
        if spd <= 0.02:
            self._last_sent_speed = -1.0
            self._publish_idle_anchor(now)
            return

        # 1) 先下发经纬度前瞻目标点，让 ArduRover 4.4.0 从 Guided_TurnRateAndSpeed 切入 Guided_WP 子模式
        msg = GlobalPositionTarget()
        msg.header.stamp = rospy.Time.now()
        msg.coordinate_frame = GlobalPositionTarget.FRAME_GLOBAL_INT
        msg.type_mask = (
            GlobalPositionTarget.IGNORE_ALTITUDE
            | GlobalPositionTarget.IGNORE_VX
            | GlobalPositionTarget.IGNORE_VY
            | GlobalPositionTarget.IGNORE_VZ
            | GlobalPositionTarget.IGNORE_AFX
            | GlobalPositionTarget.IGNORE_AFY
            | GlobalPositionTarget.IGNORE_AFZ
            | GlobalPositionTarget.IGNORE_YAW
            | GlobalPositionTarget.IGNORE_YAW_RATE
        )
        msg.latitude = float(sp["lat"])
        msg.longitude = float(sp["lon"])
        msg.altitude = 0.0
        self.pub_raw_global.publish(msg)

        # 2) 再节流同步期望航速 (<= 2.5Hz, 变化 >= 0.07 m/s 即更新；仅 ACK 成功后才更新 _last_sent_speed)
        if (abs(spd - self._last_sent_speed) >= 0.07 and now - self._last_speed_cmd_ts >= 0.4
                and not (self._speed_worker and self._speed_worker.is_alive())):
            self._last_speed_cmd_ts = now
            self._try_change_speed_async(spd)

    def spin(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            now = time.time()
            with self._lock:
                tick = time.monotonic()
                self._control_tick(tick)
                rc_valid = self.rc_ts > 0 and tick - self.rc_ts <= 2.0
                telem = {
                    "hold_ack": self.hold_ack,
                    "fc_age_s": round(tick - self.fc_ts, 3),
                    "gps_age_s": round(tick - min(self.gps_ts, self.fix_ts), 3),
                    "heading_age_s": round(tick - self.heading_ts, 3),
                    "type": "telem",
                    "boat_id": self.boat_id,
                    "agent_port": self.listen_port,
                    "fc_connected": self.fc_connected,
                    "armed": self.armed,
                    "mode": self.mode,
                    "rc_ch1": self.rc_ch1,
                    "rc_ch3": self.rc_ch3,
                    "rc_ch5": self.rc_ch5 if rc_valid else 0,
                    "rc_ch6": self.rc_ch6 if rc_valid else 0,
                    "rc_out": list(self.rc_out),
                    "lat": self.lat,
                    "lon": self.lon,
                    "gps_fix": self.gps_fix,
                    "satellites": self.satellites,
                    "hdop": self.hdop,
                    "heading_deg": self.heading_deg,
                    "speed_mps": self.speed_mps,
                    "vx_enu_mps": round(self.vx_enu_mps, 4),
                    "vy_enu_mps": round(self.vy_enu_mps, 4),
                    "vel_valid": bool(self.vel_enu_ts > 0 and tick - self.vel_enu_ts <= 1.5),
                    "gps_stamp_s": round(self.gps_stamp_s, 4),
                    "gps_seq": int(self.gps_seq),
                    "imu_r_radps": round(self.imu_r_radps, 4) if (self.imu_ts > 0 and tick - self.imu_ts <= 1.0) else 0.0,
                    "sent_speed_mps": round(self._last_sent_speed, 3) if self._last_sent_speed >= 0 else -1.0,
                    "battery_v": self.battery_v if tick - self.battery_ts <= 5.0 else 0.0,
                    "ts": now,
                }
                target_addr = self.gcs_addr
                need_bcast = (tick - self.last_gcs_rx_ts) > 3.0 and (tick - self._last_bcast_ts) >= 1.0
                if need_bcast:
                    self._last_bcast_ts = tick

            raw = json.dumps(telem, separators=(",", ":")).encode("utf-8")
            try:
                self.sock.sendto(raw, target_addr)
            except OSError:
                pass
            if need_bcast:
                try:
                    self.sock.sendto(raw, ("255.255.255.255", self.gcs_port))
                except OSError:
                    pass
            rate.sleep()


def main():
    parser = argparse.ArgumentParser(description="USV ROS1 MAVROS Formation Agent v2")
    parser.add_argument("--boat-id", required=True, help="例如 usv0 / usv1 / usv2 / usv3")
    parser.add_argument("--gcs-host", default="192.168.43.30", help="初始 Mac 上位机 IP（支持自动学习与广播发现）")
    parser.add_argument("--gcs-port", type=int, default=15000, help="上位机 UDP 端口")
    parser.add_argument("--listen-port", type=int, default=15100, help="本机监听指令端口")
    parser.add_argument("--watchdog", type=float, default=3.5, help="控制指令失联保护超时(秒)")
    args = parser.parse_args()

    rospy.init_node("usv_formation_agent_{}".format(args.boat_id), anonymous=False)
    agent = USVMavrosAgent(
        boat_id=args.boat_id,
        gcs_host=args.gcs_host,
        gcs_port=args.gcs_port,
        listen_port=args.listen_port,
        watchdog_s=args.watchdog,
    )
    agent.spin()


if __name__ == "__main__":
    main()
