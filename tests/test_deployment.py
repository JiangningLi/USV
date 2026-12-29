"""在临时目录模拟船上已有安装，替换全部服务、提权和 ROS 调用。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import deploy


class DeployTests(unittest.TestCase):
    def exercise(self, fail):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            folder = home / "usv_formation_agent"
            folder.mkdir()
            agent = folder / "usv_mavros_agent.py"
            run = folder / "run_agent.sh"
            agent.write_text("# old")
            run.write_text("cmd --boat-id usv0 --old")
            for name in deploy.STARTUP:
                (home / name).write_text("# original")
                (home / name).chmod(0o755)
            check, update = deploy.plan("usv0", {"agent_port": 15100}, "127.0.0.1", 15000, True)
            self.assertIn(deploy.DISARMED, check)
            # 从生成的暂存步骤开始，完全跳过远端预检。
            body = update[len(check):].replace("/usr/local/bin/", '"$HOME"/')
            body = body.replace("sudo -n install", "install").replace("sudo -n systemctl", "fake_ctl")
            body = body.replace("systemctl is-active", "fake_ctl is-active")
            body = body.replace("sleep 4", ":").replace("timeout 6 rosnode", "fake_verify")
            self.assertNotIn("sudo", body)
            self.assertNotIn("systemctl", body)
            script = """
set -eo pipefail
fake_ctl() { return 0; }
fake_verify() { return "$FAIL"; }
sha256sum() { shasum -a 256 "$@"; }
""" + body
            result = subprocess.run(["bash", "-c", script], cwd=folder, text=True, capture_output=True,
                                    env=dict(os.environ, HOME=tmp, FAIL=str(int(fail))))
            self.assertEqual(result.returncode, int(fail), result.stderr)
            self.assertEqual(agent.read_bytes(), b"# old" if fail else deploy.SOURCE.read_bytes())
            self.assertIn("--old" if fail else "--listen-port 15100", run.read_text())
            for name in deploy.STARTUP:
                src_dir = ROOT.parent / "usv_fleet_scripts"
                if not (src_dir / name).exists():
                    src_dir = ROOT / "onboard" / "fleet_scripts"
                expected = b"# original" if fail else (src_dir / name).read_bytes()
                self.assertEqual((home / name).read_bytes(), expected)
            self.assertFalse(list(folder.glob(".deploy.*")))

    def test_upgrade(self):
        self.exercise(False)

    def test_rollback_after_failed_verification(self):
        self.exercise(True)
