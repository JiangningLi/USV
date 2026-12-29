#!/usr/bin/env python3
"""
充电开机后一键四船升级同步脚本 (支持 --dry-run / --check / --only usvX)。

在确认所有目标船飞控在线且 DISARMED（未解锁）后，并行完成：
  1. 硬件体检：检查磁盘剩余空间、Boat 2/3 USB 2.0 速率、usv-mavros.service 及 GCS_URL="" 防泛洪；
  2. 船端代理部署：复用 tools/deploy.py 校验 SHA256 + py_compile + 自动回滚更新 usv_mavros_agent.py；
  3. 飞控参数调优与回读校验（通过 MAVROS /mavros/param/set & get，自动持久化到飞控 FRAM/EEPROM）：
     - 航迹与防转圈：SR2_POSITION=10, SR2_RC_CHAN=5, WP_RADIUS=0.35, WP_PIVOT_ANGLE=55, WP_PIVOT_RATE=60
     - CH5 中档 GPS 顶风定点：MODE3=5(LOITER), MODE4=5(LOITER), LOIT_RADIUS=1.5, LOIT_SPEED_GAIN=0.4, LOIT_TYPE=0
     - 严格只读核查 GPS_TYPE / GPS_AUTO_CONFIG / FRAME_CLASS / GUID_OPTIONS，绝不误改；
  4. Boat 2 (usv3, .189) 与 Boat 3 (usv1, .9) 关闭 5G 自动重连，锁定纯 2.4G (hddjp_EXT2.4G)。
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import deploy  # noqa: E402
from fleet_ops import DISARMED, config, detect_local_ip, remote  # noqa: E402

# (param_name, is_int, target_value)
FC_PARAM_UPGRADES = [
    ("SR2_POSITION", True, 10),
    ("SR2_RC_CHAN", True, 5),
    ("WP_RADIUS", False, 0.35),
    ("WP_PIVOT_ANGLE", True, 55),
    ("WP_PIVOT_RATE", True, 60),
    ("MODE3", True, 5),
    ("MODE4", True, 5),
    ("LOIT_RADIUS", False, 0.7),
    ("LOIT_SPEED_GAIN", False, 0.65),
    ("LOIT_TYPE", True, 0),
]

FC_PARAM_READONLY_INSPECT = [
    "GPS_TYPE",
    "GPS_AUTO_CONFIG",
    "FRAME_CLASS",
    "MODE1",
    "MODE2",
    "MODE5",
    "MODE6",
    "GUID_OPTIONS",
    "CRUISE_SPEED",
]

NANO_24G_ONLY_BOATS = {"usv1", "usv3"}


def build_check_script(bid: str) -> str:
    extra_usb = "lsusb -t | head -n 20 || true" if bid in NANO_24G_ONLY_BOATS else "echo '(NX NVMe, skip USB check)'"
    inspect_list = json.dumps([p[0] for p in FC_PARAM_UPGRADES] + FC_PARAM_READONLY_INSPECT)
    return f"""set -eo pipefail
echo "=== [1] Disk & Services ({bid}) ==="
df -h / | tail -n 1
systemctl is-active usv-mavros.service usv-formation-agent.service || true
grep -E 'GCS_URL|FCU_URL' /etc/default/usv-mavros 2>/dev/null || true
nmcli -t -f NAME,TYPE,DEVICE,AUTOCONNECT connection show 2>/dev/null | grep -i wifi || true
{extra_usb}
echo "=== [2] FC Disarmed & Param Readback ==="
{DISARMED}
source /opt/ros/noetic/setup.bash
timeout 25 python3 - <<'PY'
import json, rospy
from mavros_msgs.srv import ParamGet
rospy.init_node("usv_param_inspect", anonymous=True, disable_signals=True)
rospy.wait_for_service("/mavros/param/get", timeout=8)
pget = rospy.ServiceProxy("/mavros/param/get", ParamGet)
out = {{}}
for name in {inspect_list}:
    try:
        r = pget(param_id=name)
        if r.success:
            out[name] = r.value.real if abs(r.value.real) > 1e-9 else r.value.integer
        else:
            out[name] = None
    except Exception as exc:
        out[name] = f"ERR:{{exc}}"
print("PARAMS_JSON=" + json.dumps(out, sort_keys=True))
PY
"""


def build_fc_and_wifi_upgrade_script(bid: str) -> str:
    params_repr = repr(FC_PARAM_UPGRADES)
    readonly_repr = repr(FC_PARAM_READONLY_INSPECT)
    wifi_lock = ""
    if bid in NANO_24G_ONLY_BOATS:
        wifi_lock = r"""
echo "=== [4] Lock Nano Wi-Fi to pure 2.4G (disable 5G autoconnect) ==="
while IFS=: read -r cname ctype; do
  if [ "$ctype" = "802-11-wireless" ]; then
    case "$cname" in
      *5G*|*5g*)
        sudo -n nmcli connection modify "$cname" connection.autoconnect no || true
        echo "Disabled autoconnect on 5G profile: $cname"
        ;;
      *2.4G*|*2.4g*)
        sudo -n nmcli connection modify "$cname" connection.autoconnect yes connection.autoconnect-priority 100 || true
        echo "Enabled priority autoconnect on 2.4G profile: $cname"
        ;;
    esac
  fi
done < <(nmcli -t -f NAME,TYPE connection show 2>/dev/null || true)
"""
    return f"""set -eo pipefail
sudo -S -p '' -v
{DISARMED}
echo "=== [3] Apply & Verify ArduRover FC Params ({bid}) ==="
source /opt/ros/noetic/setup.bash
timeout 40 python3 - <<'PY'
import json, sys, time, rospy
from mavros_msgs.msg import ParamValue
from mavros_msgs.srv import ParamGet, ParamSet

rospy.init_node("usv_param_upgrade", anonymous=True, disable_signals=True)
rospy.wait_for_service("/mavros/param/set", timeout=8)
rospy.wait_for_service("/mavros/param/get", timeout=8)
pset = rospy.ServiceProxy("/mavros/param/set", ParamSet)
pget = rospy.ServiceProxy("/mavros/param/get", ParamGet)

targets = {params_repr}
failed = []
verified = {{}}
for name, is_int, val in targets:
    pv = ParamValue(integer=int(val), real=0.0) if is_int else ParamValue(integer=0, real=float(val))
    ok = False
    actual = None
    for _ in range(3):
        try:
            r = pset(param_id=name, value=pv)
            time.sleep(0.08)
            g = pget(param_id=name)
            if g.success:
                actual = g.value.integer if is_int and abs(g.value.real) < 1e-9 else (g.value.real if not is_int else g.value.integer)
                if abs(float(actual) - float(val)) <= 1e-3:
                    ok = True
                    break
        except Exception as exc:
            actual = f"ERR:{{exc}}"
        time.sleep(0.15)
    verified[name] = actual
    if not ok:
        failed.append((name, val, actual))

ro_vals = {{}}
for name in {readonly_repr}:
    try:
        g = pget(param_id=name)
        ro_vals[name] = (g.value.real if abs(g.value.real) > 1e-9 else g.value.integer) if g.success else None
    except Exception as exc:
        ro_vals[name] = f"ERR:{{exc}}"

print("VERIFIED_PARAMS=" + json.dumps(verified, sort_keys=True))
print("READONLY_PARAMS=" + json.dumps(ro_vals, sort_keys=True))
if failed:
    print("FAILED_PARAMS=" + json.dumps(failed), file=sys.stderr)
    sys.exit(2)
PY
{wifi_lock}
echo "UPGRADE_OK {bid}"
"""


def run_for_boat(bid: str, boat: dict, local_ip: str, gcs_port: int, mode: str) -> tuple:
    label = f"{bid}({boat.get('boat_label', bid)}, {boat['host']})"
    if mode == "dry-run":
        deploy.plan(bid, boat, local_ip, gcs_port, with_startup=False)
        build_check_script(bid)
        build_fc_and_wifi_upgrade_script(bid)
        return bid, True, f"[DRY-RUN OK] {label}: agent + {len(FC_PARAM_UPGRADES)} FC params" + (
            " + pure-2.4G lock" if bid in NANO_24G_ONLY_BOATS else ""
        )

    if mode == "check":
        res = remote(bid, build_check_script(bid), sudo=False, timeout=35)
        return bid, res.returncode == 0, f"--- {label} (rc={res.returncode}) ---\n{res.stdout}{res.stderr}".strip()

    # mode == "apply":
    # 1) Deploy updated usv_mavros_agent.py (uses built-in DISARMED check + SHA256 + rollback)
    _, deploy_script = deploy.plan(bid, boat, local_ip, gcs_port, with_startup=False)
    r1 = remote(bid, deploy_script, sudo=True, timeout=60)
    if r1.returncode != 0:
        return bid, False, f"--- {label} AGENT DEPLOY FAILED (rc={r1.returncode}) ---\n{r1.stdout}{r1.stderr}".strip()

    # 2) Apply FC params + readback verification + Boat 2/3 pure-2.4G lock
    r2 = remote(bid, build_fc_and_wifi_upgrade_script(bid), sudo=True, timeout=60)
    ok = r2.returncode == 0
    return bid, ok, (
        f"--- {label} ({'OK' if ok else f'FC/WIFI FAILED rc={r2.returncode}'}) ---\n"
        f"[Agent] VERIFIED\n{r2.stdout}{r2.stderr}"
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["usv0", "usv1", "usv2", "usv3"], help="仅对单条船执行")
    parser.add_argument("--ip", help="上位机本机 IP（默认自动探测）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="离线校验脚本生成，不联网")
    group.add_argument("--check", action="store_true", help="只读巡检磁盘、USB2.0、服务和当前飞控参数")
    args = parser.parse_args()

    cfg = config()
    mode = "dry-run" if args.dry_run else ("check" if args.check else "apply")
    local_ip = args.ip or ("127.0.0.1" if args.dry_run else detect_local_ip(cfg))
    if not local_ip:
        print("无法自动探测本机 Wi-Fi IP，请用 --ip 192.168.7.xxx 指定", file=sys.stderr)
        return 1
    gcs_port = int(cfg["network"]["gcs_udp_port"])
    targets = [args.only] if args.only else [bid for bid, b in cfg["fleet"].items() if b.get("mode") == "real"]

    print(f"Mode={mode} | GCS={local_ip}:{gcs_port} | Targets={','.join(targets)}")
    all_ok = True
    with ThreadPoolExecutor(max_workers=max(1, len(targets))) as pool:
        futs = [pool.submit(run_for_boat, bid, cfg["fleet"][bid], local_ip, gcs_port, mode) for bid in targets]
        for fut in futs:
            bid, ok, msg = fut.result()
            print(msg)
            if not ok:
                all_ok = False
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
