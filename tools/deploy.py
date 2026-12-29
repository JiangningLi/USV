"""更新已安装 usv-formation-agent.service 的四条船，不改飞控和 MAVROS 配置。"""
import argparse
import base64
import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv4Address

from fleet_ops import DISARMED, ROOT, config, detect_local_ip, remote

SOURCE = ROOT / "onboard/usv_mavros_agent.py"
SERVICE = "usv-formation-agent.service"
STARTUP = ("usv_wifi_guard.sh", "usv_start_mavros.sh")


def _startup_script_path(name):
    local_dir = ROOT / "onboard" / "fleet_scripts" / name
    if local_dir.is_file():
        return local_dir
    return ROOT.parent / "usv_fleet_scripts" / name


def startup_steps():
    """仅替换已安装的两个脚本。运行中的服务保留到下次启动。"""
    check, stage, install, restore = [], [], [], []
    for name in STARTUP:
        content = _startup_script_path(name).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        path = "/usr/local/bin/" + name
        check.append(f"test -f {path} && test -x {path} || exit 1")
        stage.extend([
            f'echo {base64.b64encode(content).decode()} | base64 -d > "$stage/{name}"',
            f'echo "{digest}  $stage/{name}" | sha256sum -c -',
            f'bash -n "$stage/{name}"',
            f'cp {path} "$stage/old-{name}"',
        ])
        install.extend([f'sudo -n install -m 755 "$stage/{name}" {path}',
                        f'echo "{digest}  {path}" | sha256sum -c -'])
        restore.append(f'sudo -n install -m 755 "$stage/old-{name}" {path} || failed=1')
    return tuple("\n".join(lines) for lines in (check, stage, install, restore))


def plan(bid, boat, ip, gcs_port, with_startup=False):
    check_boot, stage_boot, install_boot, restore_boot = startup_steps() if with_startup else ("",)*4
    if bid not in ("usv0", "usv1", "usv2", "usv3"):
        raise ValueError("船号无效")
    ip = IPv4Address(ip)
    agent = SOURCE.read_bytes()
    compile(agent, str(SOURCE), "exec")
    digest = hashlib.sha256(agent).hexdigest()
    port = int(boat["agent_port"])
    if not (0 < port <= 65535 and 0 < gcs_port <= 65535):
        raise ValueError("端口无效")
    run = f"""#!/usr/bin/env bash
set -e
source /opt/ros/noetic/setup.bash
exec python3 "$HOME/usv_formation_agent/usv_mavros_agent.py" --boat-id {bid} --gcs-host {ip} --gcs-port {gcs_port} --listen-port {port}
"""
    check = f"""set -eo pipefail
cd "$HOME/usv_formation_agent"
test -f usv_mavros_agent.py
grep -Fq -- '--boat-id {bid} ' run_agent.sh
systemctl is-active --quiet usv-mavros.service
systemctl is-enabled --quiet {SERVICE}
{check_boot}
sudo -S -p '' -v
{DISARMED}
"""
    update = check + f"""
stage=$(mktemp -d .deploy.XXXXXX)
trap 'rm -rf "$stage"' EXIT
{stage_boot}
echo '{base64.b64encode(agent).decode()}' | base64 -d > "$stage/agent.py"
echo '{base64.b64encode(run.encode()).decode()}' | base64 -d > "$stage/run.sh"
echo "{digest}  $stage/agent.py" | sha256sum -c -
python3 -m py_compile "$stage/agent.py"
bash -n "$stage/run.sh"
chmod 755 "$stage/agent.py" "$stage/run.sh"
cp -p usv_mavros_agent.py "$stage/old.py"
cp -p run_agent.sh "$stage/old.sh"
rollback() {{
  trap - ERR
  failed=0
  mv -f "$stage/old.py" usv_mavros_agent.py || failed=1
  mv -f "$stage/old.sh" run_agent.sh || failed=1
  {restore_boot}
  sudo -n systemctl restart {SERVICE} || failed=1
  if [ "$failed" -ne 0 ]; then
    trap - EXIT
    echo "回滚未完成，检查 $PWD/$stage 与服务状态" >&2
  else
    echo "已还原本船文件并请求重启旧版服务" >&2
  fi
  exit 1
}}
trap rollback ERR
{install_boot}
mv -f "$stage/agent.py" usv_mavros_agent.py
mv -f "$stage/run.sh" run_agent.sh
sudo -n systemctl restart {SERVICE}
sleep 4
systemctl is-active --quiet {SERVICE}
systemctl is-active --quiet usv-mavros.service
echo "{digest}  usv_mavros_agent.py" | sha256sum -c -
timeout 6 rosnode ping -c 1 /usv_formation_agent_{bid}
echo "VERIFIED {bid}"
"""
    return check, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ip", nargs="?", help="Mac 的 Wi-Fi 地址，默认取 en0")
    parser.add_argument("boat", nargs="?", default="all")
    parser.add_argument("--only", choices=["usv0","usv1","usv2","usv3"])
    parser.add_argument("--with-startup", action="store_true", help="同时更新已安装的 Wi-Fi 和 MAVROS 脚本，保留配置且不重启这两个服务")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="纯离线生成并校验脚本")
    group.add_argument("--check", action="store_true", help="仅远程检查，不更新")
    args = parser.parse_args()
    cfg = config()
    ip = args.ip or ("127.0.0.1" if args.dry_run else detect_local_ip(cfg))
    try:
        addr = IPv4Address(ip)
        if not args.dry_run and (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
            raise ValueError
    except ValueError:
        parser.error("请显式传入 Mac 在船队网络上的 IPv4 地址")
    target = args.only or args.boat
    ids = [f"usv{i}" for i in range(4)] if target == "all" else [target]
    boats = cfg["fleet"]
    if any(b not in boats or boats[b]["mode"] != "real" for b in ids):
        parser.error("仅部署配置中存在的实船，请核对船号和模式")
    if len({boats[b]["host"] for b in ids}) != len(ids):
        parser.error("船队地址重复")
    scripts = {}
    for bid in ids:
        scripts[bid] = plan(bid, boats[bid], addr, int(cfg["network"]["gcs_udp_port"]), args.with_startup)
        if os.name != "nt" or shutil.which("bash"):
            for script in scripts[bid]:
                subprocess.run(["bash", "-n"], input=script.replace("\r\n", "\n").encode("utf-8"), check=True)
        print(f"{bid} · {boats[bid]['boat_label']} · 代理端口 {boats[bid]['agent_port']}", flush=True)
    if args.with_startup:
        print("包含 Wi-Fi 和 MAVROS 启动脚本，下次服务启动时生效")
    if args.dry_run:
        print("离线校验完成，未连接船只")
        return
    print(f"上位机地址 {addr}", flush=True)
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        for index in range(1 if args.check else 2):
            jobs = {b: pool.submit(remote, b, pair[index], sudo=True) for b, pair in scripts.items()}
            failed = []
            for bid, job in jobs.items():
                result = job.result()
                if result.returncode or (index and "VERIFIED "+bid not in result.stdout):
                    failed.append(bid)
                    print(bid, "失败", result.stderr.strip()[-240:] or "检查身份、服务及遥测")
                else:
                    print(bid, "代理更新并验证完成" if index else "预检通过")
            if failed:
                raise SystemExit(("预检未通过，本轮未部署 " if not index else "部分更新失败，核对版本后重试 ") + ", ".join(failed))


if __name__ == "__main__":
    main()
