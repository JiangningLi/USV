# AGENTS.md — 3+1 无人船编队项目 Agent 接手与开发规范

本文件为所有 AI 编程/运维 Agent（Antigravity、Codex、Claude Code、Cursor 等）与协作者的统一入口规范。开始任何代码修改、部署或实船诊断前，请先读完本文件与同目录的 `HANDOFF.md`。

---

## 1. 绝对不可违反的硬件与安全红线

1. **严禁对已解锁（`armed=True`）的实船执行部署、服务重启、飞控重启或电机/导航参数修改**。所有部署与写参脚本必须先核验 `DISARMED`（CH6 处于中/下档 `> 1250`）。
2. **四船逻辑 ID 与物理船号为非顺序映射，操作任何单船前必须核对下表**：
   - `usv0` = **1 号船**（领航/编队 0，Jetson NX，用户 `cwkj`，UDP `15100`，`GPS_TYPE=25`）
   - `usv3` = **2 号船**（动态入侵船/实船，Jetson Nano，用户 `wheeltec`，UDP `15103`，`GPS_TYPE=5`）
   - `usv1` = **3 号船**（编队 1，Jetson Nano，用户 `wheeltec`，UDP `15101`，`GPS_TYPE=5`）
   - `usv2` = **4 号船**（编队 2，Jetson NX，用户 `cwkj`，UDP `15102`，`GPS_TYPE=5`）
3. **严禁拔掉 2 号船、3 号船（Jetson Nano）上的 USB 2.0 集线器**：两船系统装在 SanDisk U 盘上，直插 USB 3.0 口（5 Gbps）会产生宽带射频干扰导致 UM982 GPS 丢星，必须经过 USB 2.0 Hub（480 Mbps）。
4. **严禁对未关机的船直接硬拔工控机电池**：关机前务必对在线船执行 `sync; sudo poweroff`，防止 Jetson Nano U 盘或 NX 文件系统损坏。
5. **严禁盲目覆盖飞控关键底层参数**：不要改动 `GPS_TYPE`、`GPS_TYPE2`、`FRAME_CLASS=1`、`SERVO1_FUNCTION=73`（左桨）、`SERVO3_FUNCTION=74`（右桨），不要随意把 `GPS_AUTO_CONFIG` 设为 `1`。
6. **四船共享 `SYSID_THISMAV=1`，严禁多船同时向 QGC 推流**：
   - 仅单船测航向时单独给该船设置 `/etc/usv_mavros.conf` 中 `GCS_URL="udp://@<GCS_IP>:14550"`，切换前先关闭 QGC 并把上一条船改回 `GCS_URL=""`；
   - **编队运行前四船必须全部保持 `GCS_URL=""`**，避免 2.4G Wi-Fi 被 MAVLink 全量流淹没。
7. **禁止在仓库中写入明文密码**：SSH 凭据只存放在本机 `~/.config/usv-formation/deploy.json`（参考 `deploy.json.example`），不得提交到 Git。
8. **单一真相源原则**：所有船端代理改动必须在仓库 `onboard/usv_mavros_agent.py` 中修改、通过单测，再用 `tools/deploy.py` 统一下发；禁止直接 SSH 进船手工改代码导致仓库与实船漂移。

---

## 2. 项目核心目录结构

- `main.py`：地面站启动入口（`--real` 实船 / `--sim` 6-DOF 仿真 / `--hitl` 硬件在环，默认端口 `8090`）。
- `config.yaml`：四船 IP、端口、遥控档位、控制器参数、默认航迹与围栏配置。
- `core/formation_controller.py`：编队状态机（`IDLE -> STAGING -> STAGED -> RUNNING -> COMPLETED / PAUSED_BY_RC / EMERGENCY_HOLD`）、CBF 避碰、前瞻控制、电子围栏保护、运行期抖动容忍与电池压降去抖。
- `core/fleet_link.py`：UDP 遥测收发、后台非阻塞广播发现、`LOITER` 接管识别、`SERVO1/SERVO3` 差分 PWM 映射、6-DOF 仿真与 HITL 链路。
- `core/geofence.py`：凸包电子围栏、地图标定与跨平台原子写盘（Windows/macOS/Linux 兼容）。
- `core/recorder.py`：10 Hz 编队轨迹 CSV 与 `.meta.json` 同步记录器。
- `onboard/usv_mavros_agent.py`：运行在四条船 Jetson 上的 ROS 1 Noetic + MAVROS 分布式代理（独立控制看门狗、空闲零速停桨、先航点后调速 ACK 缓存、CH5 人工接管防竞态）。
- `onboard/fleet_scripts/`：船端初始化与启动脚本副本（`setup_boat.sh`、`usv_start_mavros.sh`、`usv_wifi_guard.sh`）。
- `tools/`：
  - `fleet_ops.py`：跨平台 SSH/paramiko 封装与 `DISARMED` 安全守卫；
  - `deploy.py`：带 SHA256、`py_compile`、失败自动回滚的船端代理部署工具；
  - `apply_post_charge_upgrades.py`：四船代理 + 10 项飞控参数（含中档 `LOITER`）+ Nano 锁纯 2.4G 一键升级脚本；
  - `tune_smooth_and_comm.py`：四船油门软启动（`MOT_SLEWRATE` / `MOT_THR_MAX` / `ATC_ACCEL_MAX`）与 USB `SR0` 提频脚本；
  - `sync_gcs_ip.py`：QGC 推流目标同步脚本。
- `tests/`：离线单测与 5 场景 6-DOF 仿真回归测试（`test_safety.py`、`test_routes.py`、`test_deployment.py`）。

---

## 3. 代码修改后的必跑验证命令

### Windows PowerShell 5.1
```powershell
$env:PYTHONPATH = "$PWD;$PWD\tests"
python -m py_compile core\formation_controller.py core\fleet_link.py core\geofence.py onboard\usv_mavros_agent.py
python -m unittest tests.test_safety tests.test_routes -v
python tools\apply_post_charge_upgrades.py --dry-run
```

### macOS / Linux
```bash
PYTHONPATH="$PWD:$PWD/tests" python3 -m unittest tests.test_safety tests.test_routes -v
python3 tools/apply_post_charge_upgrades.py --dry-run
```

- 注意：Windows PowerShell 5.1 不支持 `&&` 链式语法，复杂 Python 诊断请写成独立 `.py` 脚本执行，不要使用带多层转义引号的 `python -c`。
- 注意：部分 Windows 环境下 `pandas` 可能与 `numpy` ABI 冲突，分析 `records/*.csv` 请优先使用标准库 `csv` / `json`。

---

## 4. 协作与交接维护约定

- 每次完成户外实测、飞控调参或重要 Bug 修复后，**务必更新 `HANDOFF.md` 中的“当前现场状态快照”与“待办与已知问题”**，然后一并提交 Git。
- 面向实船控制参数的调整保持务实、克制：避免引入未经实船验证的过度防御性阈值（例如过短的看门狗或过激的限速）。
