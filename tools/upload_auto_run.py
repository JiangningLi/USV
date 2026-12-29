#!/usr/bin/env python3
"""
将 5x25m S1_head_on 的第 1~4 趟（已按当前室外围栏锁定变换参数）单船轨迹
抽稀为标准 ArduRover AUTO 航点上传至指定实船飞控（仅允许在飞控已上锁时上传）。
用法:
  ./.venv/bin/python tools/upload_auto_run.py run1 [--boat usv2] [--step 10] [--set-auto-mode]
"""
import argparse
import csv
import json
import math
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.geo import enu_to_latlon
from fleet_ops import ros_python

RUN_MAP = {
    "run1": ("S1_run1_usv0.csv", "第1趟: 领航船 usv0 轨迹"),
    "run2": ("S1_run2_usv1.csv", "第2趟: 编队1 usv1 轨迹"),
    "run3": ("S1_run3_usv2.csv", "第3趟: 编队2 usv2 轨迹"),
    "run4": ("S1_run4_usv3_intruder.csv", "第4趟: 入侵船 usv3 轨迹"),
}


def load_transformed_latlon(run_key: str, step: int = 10):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fname, desc = RUN_MAP[run_key]
    csv_path = os.path.join(base, "uploads", fname)

    # 读取当前运行中的上位机 origin 与锁定的围栏变换参数
    st = json.loads(urllib.request.urlopen("http://127.0.0.1:8090/api/state", timeout=3).read())["data"]
    origin = st["origin"]
    tf = st["mission"]["transform"]
    o_lat, o_lon = float(origin["lat"]), float(origin["lon"])
    rot_deg = float(tf["rotation_deg"])
    off_e = float(tf["offset_e_m"])
    off_n = float(tf["offset_n_m"])
    scale = float(tf.get("length_scale", 1.0))
    ca, sa = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    picked = rows[::step]
    if picked[-1] is not rows[-1]:
        picked.append(rows[-1])

    wps = []
    for r in picked:
        x = float(r["east_m"]) * scale
        y = float(r["north_m"]) * scale
        e = x * ca - y * sa + off_e
        n = x * sa + y * ca + off_n
        lat, lon = enu_to_latlon(e, n, o_lat, o_lon)
        wps.append([round(lat, 7), round(lon, 7), round(e, 2), round(n, 2)])
    return fname, desc, wps, st


def sync_gcs_preview(fname: str, boat_id: str):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    txt = open(os.path.join(base, "uploads", fname), "r", encoding="utf-8").read()
    req = urllib.request.Request(
        "http://127.0.0.1:8090/api/mission/upload_csv",
        data=json.dumps({
            "csv_text": txt,
            "filename": fname,
            "mode": "single",
            "target_boat": boat_id,
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    res = json.loads(urllib.request.urlopen(req, timeout=5).read().decode())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=list(RUN_MAP.keys()))
    ap.add_argument("--boat", default="usv2")
    ap.add_argument("--step", type=int, default=10, help="10Hz CSV 抽稀步长，默认 10 => 约 41 个航点 (1Hz)")
    ap.add_argument("--speed", type=float, default=0.85, help="AUTO 巡航速度 (m/s)")
    ap.add_argument("--set-auto-mode", action="store_true", help="将 CH5 最上档 MODE5/MODE6 设为 AUTO(10)")
    args = ap.parse_args()

    fname, desc, wps, st = load_transformed_latlon(args.run, args.step)
    sync_gcs_preview(fname, args.boat)

    wps_json = json.dumps(wps)
    set_auto = "True" if args.set_auto_mode else "False"
    spd = float(args.speed)

    remote_code = f"""
import json, struct, rospy
from mavros_msgs.msg import State, Waypoint, ParamValue, Mavlink
from mavros_msgs.srv import WaypointPush, WaypointClear, ParamSet, SetMode
from sensor_msgs.msg import NavSatFix

rospy.init_node("usv_auto_uploader", anonymous=True, disable_signals=True)
st = rospy.wait_for_message("/mavros/state", State, timeout=5)
if not st.connected or st.armed:
    raise SystemExit(f"ABORT: connected={{st.connected}} armed={{st.armed}} (请先上锁再上传航点)")
gps = rospy.wait_for_message("/mavros/global_position/global", NavSatFix, timeout=5)

rospy.wait_for_service("/mavros/param/set", timeout=5)
pset = rospy.ServiceProxy("/mavros/param/set", ParamSet)
# 设置安全温和的 AUTO 巡航速度与跑完自动 HOLD
pset(param_id="WP_SPEED", value=ParamValue(integer=0, real={spd}))
pset(param_id="CRUISE_SPEED", value=ParamValue(integer=0, real={spd}))
pset(param_id="MIS_DONE_BEHAVE", value=ParamValue(integer=0, real=0.0))
if {set_auto}:
    pset(param_id="MODE5", value=ParamValue(integer=10, real=0.0))
    pset(param_id="MODE6", value=ParamValue(integer=10, real=0.0))

pts = json.loads({wps_json!r})
# ArduPilot WP0 为 Home，WP1..N 为实际轨迹航点
waypoints = [
    Waypoint(frame=0, command=16, is_current=False, autocontinue=True,
             x_lat=gps.latitude, y_long=gps.longitude, z_alt=0.0)
]
for idx, (lat, lon, e, n) in enumerate(pts):
    waypoints.append(
        Waypoint(frame=3, command=16, is_current=(idx == 0), autocontinue=True,
                 x_lat=lat, y_long=lon, z_alt=0.0)
    )

rospy.wait_for_service("/mavros/mission/clear", timeout=5)
rospy.wait_for_service("/mavros/mission/push", timeout=5)
rospy.ServiceProxy("/mavros/mission/clear", WaypointClear)()
rospy.sleep(0.2)
res = rospy.ServiceProxy("/mavros/mission/push", WaypointPush)(start_index=0, waypoints=waypoints)
print("UPLOAD_RES:", json.dumps({{"ok": res.success, "transferred": res.wp_transfered, "expected": len(waypoints)}}))
"""
    out = ros_python(args.boat, remote_code, timeout=25).strip()
    print(f"=== {args.run} ({desc}) -> {args.boat} ===")
    print(f"  航点数: {len(wps)} 个 | 起点 ENU=({wps[0][2]}, {wps[0][3]}) -> 终点 ENU=({wps[-1][2]}, {wps[-1][3]}) | AUTO航速={spd} m/s")
    print(" ", out)

    st2 = json.loads(urllib.request.urlopen("http://127.0.0.1:8090/api/state", timeout=3).read())["data"]
    print("  围栏校验:", st2["geofence_validation"])


if __name__ == "__main__":
    main()
