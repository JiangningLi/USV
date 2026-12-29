#!/usr/bin/env python3
"""
四船 ArduRover 飞控运行参数一致性同步工具（以 1 号船 usv0 为基准）。
仅同步遥控模式、解锁通道、导航速度/半径、转向与失控保护等运行级参数，
绝不覆盖各船独立的罗盘/IMU/电池电压校准与硬件舵机中立点。
"""
from fleet_ops import config, ros_python
import json
import sys
import math
from concurrent.futures import ThreadPoolExecutor

# 需要与 1 号船严格保持一致的运行级参数（区分 int / float 类型）
INT_PARAMS = [
    "MODE_CH",
    "MODE1",
    "MODE2",
    "MODE3",
    "MODE4",
    "MODE5",
    "MODE6",
    "RC6_OPTION",
    "RC6_REVERSED",
    "RC_OPTIONS",
    "ARMING_CHECK",
    "PILOT_STEER_TYPE",
    "FS_THR_ENABLE",
    "FS_ACTION",
    "FS_GCS_ENABLE",
    "MOT_PWM_TYPE",
    "SERVO1_FUNCTION",
    "SERVO3_FUNCTION",
    "CRUISE_THROTTLE",
]

FLOAT_PARAMS = [
    "CRUISE_SPEED",
    "WP_SPEED",
    "WP_RADIUS",
    "SPEED_MAX",
    "ATC_SPEED_P",
    "ATC_SPEED_I",
    "ATC_STR_RAT_P",
    "ATC_STR_RAT_I",
    "NAVL1_PERIOD",
    "NAVL1_DAMPING",
]


def fetch_params(boat_tuple, param_names):
    bid, label, host = boat_tuple
    py = f"""
import json, rospy
from mavros_msgs.srv import ParamGet
rospy.init_node('fc_param_reader_{bid}', anonymous=True, disable_signals=True)
rospy.wait_for_service('/mavros/param/get', timeout=6.0)
getp = rospy.ServiceProxy('/mavros/param/get', ParamGet)
out = {{}}
for p in {json.dumps(param_names)}:
    try:
        res = getp(param_id=p)
        if res.success:
            out[p] = {{"int": int(res.value.integer), "real": float(res.value.real)}}
    except Exception:
        pass
print("JSON_OUT:" + json.dumps(out))
"""
    raw = ros_python(bid, py, timeout=30)
    for line in raw.splitlines():
        if "JSON_OUT:" in line:
            return json.loads(line.split("JSON_OUT:", 1)[1].strip())
    return None


def push_params(boat_tuple, ref_params, int_set):
    bid, label, host = boat_tuple
    py = f"""
import json, rospy
from mavros_msgs.srv import ParamSet, ParamGet
from mavros_msgs.msg import ParamValue, State
rospy.init_node('fc_param_sync_{bid}', anonymous=True, disable_signals=True)
rospy.wait_for_service('/mavros/param/set', timeout=6.0)
state = rospy.wait_for_message("/mavros/state", State, timeout=5)
if not state.connected or state.armed:
    raise SystemExit("飞控离线或已解锁，取消参数同步")
setp = rospy.ServiceProxy('/mavros/param/set', ParamSet)
getp = rospy.ServiceProxy('/mavros/param/get', ParamGet)
ref = {json.dumps(ref_params)}
int_names = set({json.dumps(list(int_set))})
changed, ok_cnt, fail = [], 0, []
for p, val in ref.items():
    try:
        cur = getp(param_id=p)
        if not cur.success:
            fail.append(p)
            continue
        pv = ParamValue()
        if p in int_names:
            target = int(val["int"])
            pv.integer = target
            pv.real = 0.0
            same = cur.success and int(cur.value.integer) == target
        else:
            target = float(val["real"])
            pv.integer = 0
            pv.real = target
            same = cur.success and abs(float(cur.value.real) - target) < 1e-4
        if same:
            ok_cnt += 1
            continue
        res = setp(param_id=p, value=pv)
        after = getp(param_id=p)
        matches = int(after.value.integer) == target if p in int_names else abs(float(after.value.real) - target) < 1e-4
        if res.success and after.success and matches:
            ok_cnt += 1
            changed.append(f"{{p}}={{target}}")
        else:
            fail.append(p)
    except Exception as e:
        fail.append(f"{{p}}({{e}})")
print("SYNC_OUT:" + json.dumps({{"ok": ok_cnt, "changed": changed, "fail": fail}}))
"""
    raw = ros_python(bid, py, timeout=40)
    for line in raw.splitlines():
        if "SYNC_OUT:" in line:
            return json.loads(line.split("SYNC_OUT:", 1)[1].strip())
    return {"ok": 0, "changed": [], "fail": ["SSH/MAVROS_TIMEOUT"], "raw": raw[-250:]}


def main():
    fleet = config()["fleet"]
    BOATS = [(b, fleet[b]["boat_label"], fleet[b]["host"]) for b in ("usv0","usv1","usv2","usv3")]
    all_params = INT_PARAMS + FLOAT_PARAMS
    print(">>> 1. 正在从 1 号基准船 (usv0) 读取参考飞控参数 ...")
    ref = fetch_params(BOATS[0], all_params)
    if not ref or set(ref) != set(all_params):
        print("ERROR: 无法读取 1 号基准船参数！")
        sys.exit(1)

    # 若命令行传入 --wp-radius=0.6 则同步更新 4 条船（含 1 号船）的 WP_RADIUS
    wp_override = None
    for arg in sys.argv[1:]:
        if arg.startswith("--wp-radius="):
            wp_override = float(arg.split("=", 1)[1])
            if not math.isfinite(wp_override) or wp_override <= 0:
                raise SystemExit("WP_RADIUS 必须为正的有限数值")
    if wp_override is not None and "WP_RADIUS" in ref:
        ref["WP_RADIUS"] = {"int": 0, "real": wp_override}

    print(f"读取到 {len(ref)} 项基准参数:")
    for k in all_params:
        if k in ref:
            v = ref[k]["int"] if k in INT_PARAMS else round(ref[k]["real"], 4)
            print(f"  {k:20s} = {v}")

    targets = BOATS if wp_override is not None else BOATS[1:]
    print(f"\n>>> 2. 正在并行同步至 {len(targets)} 条船 ...")
    failed = False
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(push_params, b, ref, set(INT_PARAMS)): b for b in targets}
        for fut, b in futs.items():
            bid, label, host = b
            r = fut.result()
            failed |= bool(r.get("fail")) or r.get("ok") != len(ref)
            print(f"  [{bid} {label} {host}] ok={r.get('ok')}/{len(ref)} | changed({len(r.get('changed',[]))}): {', '.join(r.get('changed',[])) or '已一致'} | fail: {r.get('fail')}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
