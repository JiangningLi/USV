#!/usr/bin/env python3
"""
四船平稳性 + USB高频遥测 + Wi-Fi 锁 BSSID 一键同步脚本（强制校验 DISARMED 未解锁后执行）。

写入并回读校验：
  1. USB (SR0) 遥测提频（解决 gps_age_s 基础间隔 0.5s 偏大问题）：
     SR0_POSITION=10, SR0_EXT_STAT=5, SR0_RC_CHAN=5
  2. 船体加减速与转向柔顺化（消除猛冲、晃动与起步大电流电池压降）：
     MOT_SLEWRATE=60, MOT_THR_MAX=75, ATC_ACCEL_MAX=0.65, ATC_STR_RAT_MAX=45, WP_PIVOT_RATE=45
  3. 锁定 hddjp_EXT2.4G 的 BSSID (80:3F:5D:84:85:5E) 减少 Realtek 网卡后台扫描卡顿。
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from fleet_ops import DISARMED, config, remote  # noqa: E402

SMOOTH_AND_COMM_PARAMS = [
    ("SR0_POSITION", True, 10),
    ("SR0_EXT_STAT", True, 5),
    ("SR0_RC_CHAN", True, 5),
    ("MOT_SLEWRATE", True, 60),
    ("MOT_THR_MAX", True, 75),
    ("ATC_ACCEL_MAX", False, 0.65),
    ("ATC_STR_RAT_MAX", False, 45.0),
    ("WP_PIVOT_RATE", True, 45),
]

TARGET_BSSID = "80:3F:5D:84:85:5E"


def build_script(bid: str, lock_bssid: bool) -> str:
    params_repr = repr(SMOOTH_AND_COMM_PARAMS)
    bssid_block = ""
    if lock_bssid:
        bssid_block = f"""
echo "=== Lock Wi-Fi BSSID to {TARGET_BSSID} ({bid}) ==="
sudo -S -p '' -v
sudo -n nmcli connection modify hddjp_EXT2.4G 802-11-wireless.bssid {TARGET_BSSID} 802-11-wireless.powersave 2 || true
sudo -n iw dev wlan0 set power_save off 2>/dev/null || true
"""
    return f"""set -eo pipefail
{DISARMED}
source /opt/ros/noetic/setup.bash
timeout 35 python3 - <<'PY'
import json, sys, time, rospy
from mavros_msgs.msg import ParamValue
from mavros_msgs.srv import ParamGet, ParamSet

rospy.init_node("usv_smooth_tune", anonymous=True, disable_signals=True)
rospy.wait_for_service("/mavros/param/set", timeout=8)
rospy.wait_for_service("/mavros/param/get", timeout=8)
pset = rospy.ServiceProxy("/mavros/param/set", ParamSet)
pget = rospy.ServiceProxy("/mavros/param/get", ParamGet)

targets = {params_repr}
verified = {{}}
failed = []
for name, is_int, val in targets:
    pv = ParamValue(integer=int(val), real=0.0) if is_int else ParamValue(integer=0, real=float(val))
    ok = False
    actual = None
    for _ in range(3):
        try:
            pset(param_id=name, value=pv)
            time.sleep(0.08)
            g = pget(param_id=name)
            if g.success:
                actual = g.value.integer if is_int and abs(g.value.real) < 1e-9 else g.value.real
                if abs(float(actual) - float(val)) <= 1e-2:
                    ok = True
                    break
        except Exception as exc:
            actual = f"ERR:{{exc}}"
        time.sleep(0.15)
    verified[name] = round(float(actual), 3) if isinstance(actual, (int, float)) else actual
    if not ok:
        failed.append((name, val, actual))

print("VERIFIED=" + json.dumps(verified, sort_keys=True))
if failed:
    print("FAILED=" + json.dumps(failed), file=sys.stderr)
    sys.exit(2)
PY
{bssid_block}
echo "SMOOTH_COMM_OK {bid}"
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["usv0", "usv1", "usv2", "usv3"])
    parser.add_argument("--no-bssid", action="store_true")
    args = parser.parse_args()

    cfg = config()
    targets = [args.only] if args.only else ["usv0", "usv1", "usv2", "usv3"]
    all_ok = True

    def run_one(bid: str):
        r = remote(bid, build_script(bid, not args.no_bssid), sudo=(not args.no_bssid), timeout=45)
        return bid, r.returncode == 0, f"--- {bid} ({cfg['fleet'][bid]['boat_label']}) rc={r.returncode} ---\n{r.stdout}{r.stderr}".strip()

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for bid, ok, msg in pool.map(run_one, targets):
            print(msg)
            if not ok:
                all_ok = False
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
