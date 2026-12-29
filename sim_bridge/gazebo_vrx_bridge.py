#!/usr/bin/env python3
"""
Gazebo / VRX (ROS 1 Noetic) 多船外部 3D 水动力学联合仿真桥接节点。
将 Gazebo 中各无人船的 ROS 话题（如 /usv0/odom 或 /usv0/mavros/*）直接桥接到
Mac 上位机 usv_formation (--real 模式, UDP 15000)，无需修改上位机任何代码。

在 Ubuntu (ROS1 + Gazebo / VRX / ArduPilot SITL) 工作站上启动示例:
  source /opt/ros/noetic/setup.bash
  python3 gazebo_vrx_bridge.py --boat-id usv0 --ns /usv0 --gcs-host 192.168.43.33 --listen-port 15100
"""
import argparse
import json
import math
import socket
import threading
import time

try:
    import rospy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
except ImportError as exc:
    raise SystemExit("请在 Ubuntu ROS1 + Gazebo 环境下运行此桥接脚本: {}".format(exc))

EARTH_RADIUS_M = 6378137.0


def enu_to_latlon(east_m, north_m, ref_lat, ref_lon):
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * max(1e-6, math.cos(math.radians(ref_lat)))))
    return ref_lat + dlat, ref_lon + dlon


def latlon_to_enu(lat, lon, ref_lat, ref_lon):
    north = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    east = math.radians(lon - ref_lon) * EARTH_RADIUS_M * math.cos(math.radians(ref_lat))
    return east, north


def quat_to_rpy(x, y, z, w):
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


class GazeboUSVBridge:
    def __init__(self, boat_id, ns, gcs_host, gcs_port, listen_port, origin_lat, origin_lon):
        self.boat_id = boat_id
        self.gcs_addr = (gcs_host, int(gcs_port))
        self.listen_port = int(listen_port)
        self.origin_lat = float(origin_lat)
        self.origin_lon = float(origin_lon)

        self._lock = threading.RLock()
        self.e = 0.0
        self.n = 0.0
        self.yaw = 0.0
        self.speed = 0.0
        self.mode = "GUIDED"
        self.armed = True
        self.active_target = None  # (target_e, target_n, speed_mps)
        self.last_goto_ts = 0.0
        self.odom_ts = 0.0
        self.hold_ack = ""
        self.last_command_id = 0

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.listen_port))
        self.sock.settimeout(0.2)

        prefix = ns.rstrip("/")
        rospy.Subscriber(prefix + "/odom", Odometry, self._cb_odom, queue_size=5)
        self.pub_cmd = rospy.Publisher(prefix + "/cmd_vel", Twist, queue_size=5)

        threading.Thread(target=self._rx_loop, daemon=True).start()
        rospy.loginfo("[%s] Gazebo/VRX Bridge ready: ns=%s -> GCS %s:%d", boat_id, prefix, gcs_host, gcs_port)

    def _cb_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        _, _, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self._lock:
            if not all(math.isfinite(x) for x in (p.x, p.y, yaw, v.x, v.y)):
                return
            self.odom_ts = time.monotonic()
            self.e = float(p.x)
            self.n = float(p.y)
            self.yaw = yaw
            self.speed = math.hypot(float(v.x), float(v.y))

    def _rx_loop(self):
        while not rospy.is_shutdown():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8"))
                if not isinstance(msg, dict) or msg.get("boat_id") != self.boat_id:
                    continue
                cmd = msg.get("cmd")
                if cmd == "ping":
                    pong = {"type": "pong", "boat_id": self.boat_id, "ping_ts": msg["ping_ts"], "agent_port": self.listen_port}
                    self.sock.sendto(json.dumps(pong).encode(), addr)
                    continue
                seq = int(msg["command_id"])
                with self._lock:
                    if seq < self.last_command_id:
                        continue
                    if cmd == "goto_global" and seq > self.last_command_id:
                        lat, lon, speed = float(msg["lat"]), float(msg["lon"]), float(msg["speed_mps"])
                        if not (abs(lat) <= 90 and abs(lon) <= 180 and 0 <= speed <= 3):
                            continue
                        te, tn = latlon_to_enu(lat, lon, self.origin_lat, self.origin_lon)
                        self.active_target = (te, tn, speed)
                        self.last_goto_ts = time.monotonic()
                    elif cmd == "hold":
                        self.active_target = None
                        self.hold_ack = str(seq)
                    else:
                        continue
                    self.gcs_addr = (addr[0], self.gcs_addr[1])
                    self.last_command_id = seq
            except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
                continue

    def spin(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            now = time.time()
            tw = Twist()
            with self._lock:
                tick = time.monotonic()
                age = tick - self.odom_ts if self.odom_ts else 999.0
                if tick - self.last_goto_ts > 2.0 or age > 2.0:
                    self.active_target = None
                if self.active_target and self.armed and self.mode == "GUIDED":
                    te, tn, spd = self.active_target
                    dx, dy = te - self.e, tn - self.n
                    dist = math.hypot(dx, dy)
                    if dist > 0.2:
                        dyaw = (math.atan2(dy, dx) - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
                        tw.linear.x = min(spd, dist * 1.2) * max(0.25, math.cos(min(1.8, abs(dyaw))))
                        tw.angular.z = max(-1.2, min(1.2, dyaw * 1.8))
                lat, lon = enu_to_latlon(self.e, self.n, self.origin_lat, self.origin_lon)
                hdg = (90.0 - math.degrees(self.yaw)) % 360.0
                telem = {
                    "type": "telem",
                    "boat_id": self.boat_id,
                    "agent_port": self.listen_port,
                    "fc_connected": age <= 2.0,
                    "fc_age_s": age, "gps_age_s": age, "heading_age_s": age,
                    "fc_mode": "GUIDED" if self.active_target else "HOLD",
                    "hold_ack": self.hold_ack,
                    "armed": self.armed,
                    "mode": self.mode,
                    "rc_ch5": 1951,
                    "rc_ch6": 1051,
                    "lat": lat,
                    "lon": lon,
                    "gps_fix": 5,
                    "satellites": 18,
                    "hdop": 0.6,
                    "heading_deg": hdg,
                    "speed_mps": self.speed,
                    "battery_v": 12.4,
                    "ts": now,
                }
            self.pub_cmd.publish(tw)
            try:
                self.sock.sendto(json.dumps(telem, separators=(",", ":")).encode("utf-8"), self.gcs_addr)
            except OSError:
                pass
            rate.sleep()


def main():
    p = argparse.ArgumentParser(description="Gazebo/VRX Multi-USV Bridge -> usv_formation GCS")
    p.add_argument("--boat-id", required=True)
    p.add_argument("--ns", default="/usv0")
    p.add_argument("--gcs-host", default="192.168.43.33")
    p.add_argument("--gcs-port", type=int, default=15000)
    p.add_argument("--listen-port", type=int, default=15100)
    p.add_argument("--origin-lat", type=float, default=22.37059)
    p.add_argument("--origin-lon", type=float, default=113.53159)
    args = p.parse_args()
    rospy.init_node("gazebo_usv_bridge_" + args.boat_id, anonymous=False)
    GazeboUSVBridge(
        args.boat_id, args.ns, args.gcs_host, args.gcs_port, args.listen_port, args.origin_lat, args.origin_lon
    ).spin()


if __name__ == "__main__":
    main()
