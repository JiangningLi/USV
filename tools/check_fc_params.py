#!/usr/bin/env python3
"""
四船 ArduRover 飞控关键参数只读一致性巡检工具。
通过 SSH 调用每条船本机的 /mavros/param/get，拉取以下安全与编队关键参数并逐项比对：
  - 遥控档位: MODE_CH / FLTMODE_CH, MODE1..6 / FLTMODE1..6
  - 解锁开关: RC6_OPTION, RC6_REVERSED, RC_OPTIONS
  - 航速与航点: CRUISE_SPEED, CRUISE_THROTTLE, WP_SPEED, WP_RADIUS
  - 安全保护: ARMING_CHECK, BATT_LOW_VOLT, SYSID_THISMAV

安全承诺：全程只读（仅调用 param/get），绝不修改任何飞控参数、不解锁、不动船。
用法:
  ./.venv/bin/python tools/check_fc_params.py
"""
import json
from fleet_ops import config, ros_python
from typing import Any, Dict, List


# ArduRover 常见安全与编队关键参数及推荐基准值 (基于 1 号船实测配置)
PARAM_KEYS = [
    ("MODE_CH", "5 (CH5切模式)"),
    ("MODE1", "1 (ACRO)"),
    ("MODE2", "1 (ACRO)"),
    ("MODE3", "3 (STEERING)"),
    ("MODE4", "3 (STEERING)"),
    ("MODE5", "15 (GUIDED)"),
    ("MODE6", "15 (GUIDED)"),
    ("RC6_OPTION", "153 (ArmDisarm)"),
    ("RC6_REVERSED", "1 (最上档解锁)"),
    ("RC_OPTIONS", "含128"),
    ("CRUISE_SPEED", "1.2~1.6 m/s"),
    ("CRUISE_THROTTLE", "参考1号船"),
    ("WP_SPEED", "1.2~1.6 m/s"),
    ("WP_RADIUS", "1.5~2.5 m"),
    ("ARMING_CHECK", "室外建议开启"),
    ("BATT_LOW_VOLT", "10.0~10.5V (3S)"),
    ("SYSID_THISMAV", "1"),
]

REMOTE_PY = r"""
import json, rospy
from mavros_msgs.srv import ParamGet
rospy.init_node("usv_param_auditor", anonymous=True, disable_signals=True)
rospy.wait_for_service("/mavros/param/get", timeout=5.0)
srv = rospy.ServiceProxy("/mavros/param/get", ParamGet)
keys = KEYS_JSON
out = {}
for k in keys:
    try:
        res = srv(param_id=k)
        if res.success:
            v = res.value.integer if res.value.integer != 0 or abs(res.value.real) < 1e-9 else round(res.value.real, 3)
            out[k] = v
        else:
            out[k] = None
    except Exception:
        out[k] = None
print("PARAM_JSON=" + json.dumps(out))
"""


def query_boat(boat_id: str, keys: List[str]) -> Dict[str, Any]:
    py_code = REMOTE_PY.replace("KEYS_JSON", json.dumps(keys))
    for line in ros_python(boat_id, py_code).splitlines():
        if line.startswith("PARAM_JSON="):
            try:
                return {"online": True, "params": json.loads(line[len("PARAM_JSON="):])}
            except Exception:
                pass
    return {"online": False, "params": {}, "error": "离线或 MAVROS 未就绪"}


def main() -> None:
    cfg = config()
    keys = [k for k, _ in PARAM_KEYS]
    fleet = cfg.get("fleet", {})
    boat_ids = list(fleet.keys())
    results: Dict[str, Dict[str, Any]] = {}

    print("====================================================================================")
    print(" 四船 ArduRover 飞控关键参数一致性只读巡检")
    print("====================================================================================")
    for bid in boat_ids:
        b = fleet[bid]
        user = str(b.get("ssh_user", "wheeltec"))
        host = str(b.get("host", "127.0.0.1"))
        print(f"正在查询 {bid} ({b.get('boat_label', bid)}, {user}@{host}) ...", flush=True)
        results[bid] = query_boat(bid, keys)

    print("")
    header = f"{'参数名':<18} {'推荐基准':<18}" + "".join(f"{bid:<14}" for bid in boat_ids) + "一致性"
    print(header)
    print("-" * len(header))

    mismatches = 0
    for k, ref_hint in PARAM_KEYS:
        vals = []
        row_str = f"{k:<18} {ref_hint:<18}"
        for bid in boat_ids:
            r = results[bid]
            if not r["online"]:
                cell = "OFFLINE"
            else:
                v = r["params"].get(k)
                cell = "--" if v is None else str(v)
                if v is not None:
                    vals.append(cell)
            row_str += f"{cell:<14}"
        unique_vals = set(vals)
        if len(vals) != len(boat_ids):
            flag = "数据不完整"
            mismatches += 1
        elif len(unique_vals) == 1:
            flag = "一致"
        else:
            flag = "⚠️ 存在差异"
            mismatches += 1
        print(row_str + flag)

    print("-" * len(header))
    online_cnt = sum(1 for r in results.values() if r["online"])
    print(f"巡检完成: {online_cnt}/{len(boat_ids)} 艘船在线，发现 {mismatches} 项参数差异。")
    if mismatches > 0:
        print("提示：下水前务必核对标有 ⚠️ 的通道/解锁/速度参数，确保四船遥控器行为完全一致！")


if __name__ == "__main__":
    main()
