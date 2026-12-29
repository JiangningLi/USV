#!/usr/bin/env python3
"""
一键同步四船 MAVROS 的 QGC 推流目标 IP (GCS_URL) 到当前 Mac Wi-Fi IP。
从 config.yaml 读取各船地址，只在确认飞控在线且未解锁时更新。
"""
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv4Address
import shlex
import subprocess
import sys

from fleet_ops import DISARMED, config, detect_local_ip, remote


def detect_mac_ip() -> str:
    ip = detect_local_ip()
    if ip:
        return ip
    raise SystemExit("未能自动检测到本机 Wi-Fi IP，请手动传入: python tools/sync_gcs_ip.py <LOCAL_IP>")


def sync_one(bid, mac_ip):
    port = 14560 + int(bid[-1])
    root_sh = f"""#!/usr/bin/env bash
set -e
test -s /etc/usv_mavros.conf
cp -p /etc/usv_mavros.conf /etc/usv_mavros.conf.before-gcs
if grep -q "^GCS_URL=" /etc/usv_mavros.conf; then
  sed -i 's|^GCS_URL=.*|GCS_URL="udp://@{mac_ip}:{port}"|' /etc/usv_mavros.conf
else
  echo 'GCS_URL="udp://@{mac_ip}:{port}"' >> /etc/usv_mavros.conf
fi
systemctl restart usv-mavros.service
sleep 2
systemctl restart usv-formation-agent.service
echo "OK {bid} -> $(grep '^GCS_URL=' /etc/usv_mavros.conf)"
"""
    result = remote(bid, "set -e\n"+DISARMED+"\nsudo -S -p '' bash -c "+shlex.quote(root_sh), sudo=True)
    return result.returncode == 0, result.stdout.strip() if not result.returncode else bid+" 同步失败"


def main():
    mac_ip = IPv4Address(sys.argv[1] if len(sys.argv) > 1 else detect_mac_ip())
    if mac_ip.is_unspecified or mac_ip.is_loopback or mac_ip.is_multicast:
        raise SystemExit("请使用船队网络中的 Mac 地址")
    ids = [b for b, cfg in config()["fleet"].items() if cfg["mode"] == "real"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda b: sync_one(b, mac_ip), ids))
    for ok, message in results:
        print(message)
    if not ids or not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
