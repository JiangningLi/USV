#!/usr/bin/env python3
"""四船共用的 SSH 入口。仅连接本机已信任的船，密码不进入命令行。"""
import base64
import json
import os
import re
import shlex
import socket
import subprocess
import sys
from ipaddress import IPv4Address
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTH = Path.home() / ".config/usv-formation/deploy.json"


# 仅在遥测确认飞控在线且未解锁时更新。检查一次，在切换前再检查一次。
DISARMED = """
source /opt/ros/noetic/setup.bash
timeout 10 python3 - <<'CHECK'
import rospy
from mavros_msgs.msg import State
rospy.init_node("usv_deploy_check", anonymous=True, disable_signals=True)
state = rospy.wait_for_message("/mavros/state", State, timeout=6)
if not state.connected or state.armed:
    raise SystemExit("飞控离线或已解锁，取消更新")
CHECK
"""


def password(bid):
    if not AUTH.is_file():
        return ""
    if os.name != "nt" and (AUTH.stat().st_mode & 0o077):
        raise PermissionError("请将本机部署配置权限设为 600")
    return json.loads(AUTH.read_text(encoding="utf-8")).get(bid, "")


if __name__ == "__main__" and os.getenv("USV_ASKPASS"):
    # OpenSSH 通过管道读取，禁止直接运行输出到终端。
    if not sys.stdout.isatty() and len(sys.argv) == 2 and "password" in sys.argv[1].lower():
        print(password(os.environ["USV_ASKPASS"]))
        sys.exit(0)
    sys.exit(1)


def config():
    import yaml
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for bid, boat in cfg["fleet"].items():
        if not re.fullmatch(r"usv[0-3]", bid) or not re.fullmatch(r"[a-z_][a-z0-9_-]*", boat["ssh_user"]):
            raise ValueError("船号或用户格式无效")
        IPv4Address(boat["host"])
    return cfg


def detect_local_ip(cfg=None) -> str:
    """跨平台自动探测本机通往船队网段的本机 IPv4 地址（兼容 Windows / macOS / Linux）。"""
    cfg = cfg or config()
    hosts = [b["host"] for b in cfg.get("fleet", {}).values() if b.get("mode") == "real" and b.get("host")]
    for h in hosts:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((h, 15100))
            ip = s.getsockname()[0]
            s.close()
            addr = IPv4Address(ip)
            if not (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
                return ip
        except Exception:
            pass
    if os.name != "nt":
        for iface in ("en0", "en1"):
            try:
                ip = subprocess.check_output(["ipconfig", "getifaddr", iface], text=True, stderr=subprocess.DEVNULL).strip()
                if ip:
                    return ip
            except Exception:
                pass
    return ""


def _remote_paramiko(boat, pw, script, *, sudo=False, timeout=45):
    import paramiko
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        cli.connect(boat["host"], username=boat["ssh_user"], password=pw, timeout=8)
        stdin, stdout, stderr = cli.exec_command("bash -c " + shlex.quote(script), timeout=timeout)
        if sudo and pw:
            stdin.write(pw + "\n")
            stdin.flush()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        return subprocess.CompletedProcess([], code, out, err)
    except Exception as exc:
        return subprocess.CompletedProcess([], 124, "", f"SSH 失败: {exc}")
    finally:
        cli.close()


def remote(bid, script, *, sudo=False, timeout=45):
    boat = config()["fleet"][bid]
    if os.name == "nt":
        pw = password(bid)
        if not pw:
            return subprocess.CompletedProcess(
                [], 1, "",
                f"缺少 {bid} 的本机 SSH 凭据：请参考 deploy.json.example 创建 {AUTH}",
            )
        try:
            import paramiko  # noqa: F401
            return _remote_paramiko(boat, pw, script, sudo=sudo, timeout=timeout)
        except ImportError:
            pass
    target = boat["ssh_user"] + "@" + boat["host"]
    env = dict(os.environ, SSH_ASKPASS=str(Path(__file__).resolve()),
               SSH_ASKPASS_REQUIRE="force", USV_ASKPASS=bid, DISPLAY=":0")
    # 远程脚本只含代码。stdin 专供 sudo，登录口令由本地 askpass 提供。
    cmd = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=6",
           "-o", "NumberOfPasswordPrompts=1", target, "bash -c " + shlex.quote(script)]
    try:
        return subprocess.run(cmd, input=(password(bid)+"\n" if sudo else ""),
                              capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess([], 124, "", "SSH 超时，需核对船端状态")


def ros_python(bid, code, timeout=35):
    data = base64.b64encode(code.encode()).decode()
    return remote(bid, "source /opt/ros/noetic/setup.bash && echo " + data +
                  " | base64 -d | timeout 30 python3 -", timeout=timeout).stdout
