# HANDOFF.md — 3+1 无人船编队项目交接快照

> **最后更新**：2026-12-31<br>
> **适用对象**：新接手的 AI Agent 与项目协作者（配合同目录 `AGENTS.md` 和 `docs/FIELD_SOP.md` 食用）

---

## 1. 项目一句话概览

4 条 70×30 cm 双桨差速无人船（3 条编队船 + 1 条动态入侵船），全部运行统一官方固件 **ArduRover V4.4.0 (`9279df61`)** + **UM982 双天线 GNSS/航向** + **Jetson NX/Nano (Ubuntu 20.04, ROS 1 Noetic, MAVROS)**；岸上 Windows / macOS 电脑运行本仓库 Web 地面站（`http://127.0.0.1:8090`），通过 10 Hz UDP 与四船机载代理通信，支持 5×25 m 编队跟踪、电子围栏、动态避碰、分船航线与 6-DOF 仿真/HITL。

---

## 2. 当前硬件、固件与网络拓扑（截至 2026-12-29）

**2026-12-31 软件快照**　新增独立的 `config_v6_field.yaml`，默认使用 `v6_online` 和正面对遇场景。旧配置继续默认运行 classic。已完成离线回归，尚无 v6 实船或 Jetson 计时结果，未部署、未修改任何船端参数。

### 2.1 四船精确清单
| 物理船号 | 逻辑 ID | 角色 | 机载电脑 & 存储 | SSH 用户 | 最新路由器 IP | 已知 MAC | GPS / 飞控关键配置 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1 号船** | `usv0` | 领航/编队 0 | Jetson NX (NVMe ~110G 空闲) | `cwkj` | `192.168.30.221` | `dc-4a-9e-e0-1f-42` | Pixhawk6C, `GPS_TYPE=25`, UM982 接 `GPS1/SERIAL3` (`230400`) |
| **2 号船** | `usv3` | 入侵船/实船 | Jetson Nano + **USB 2.0 Hub** (~19G 空闲) | `wheeltec` | `192.168.30.211` | `d8-f2-ca-4a-db-98` | Pixhawk6C, `GPS_TYPE=5, GPS_TYPE2=5`, UM982 接 `TELEM2/SERIAL2` |
| **3 号船** | `usv1` | 编队 1 | Jetson Nano + **USB 2.0 Hub** (~19G 空闲) | `wheeltec` | `192.168.30.183` | `30-24-32-05-c4-86` | Pixhawk6C, `GPS_TYPE=5, GPS_TYPE2=5`, UM982 接 `TELEM2/SERIAL2` |
| **4 号船** | `usv2` | 编队 2 | Jetson NX (NVMe ~107G 空闲) | `cwkj` | `192.168.30.129` | `dc-4a-9e-e0-1f-7c` | Pixhawk6C, `GPS_TYPE=5, GPS_TYPE2=5`, UM982 接 `GPS1/SERIAL3` |

- **全队固件已统一**：4 号船已于 2026-12-21 重刷为与 1/2/3 号船完全一致的官方 `ArduRover V4.4.0 (9279df61)`，原厂 861 项参数备份保存在 `records/boat4_backup_20261221.params` 和 `records/boat4_restore_guided_20261221.params`。
- **差分推进映射**：四船统一为 `SERVO1_FUNCTION=73`（左桨 `rc_out[0]`）、`SERVO3_FUNCTION=74`（右桨 `rc_out[2]`）、`SERVO2=0`、`FRAME_CLASS=1`。
- **遥控器三段开关统一定义**：
  - **CH5**：最下档 (`~1051`) = `ACRO` 手动 | 中间档 (`~1501`) = **`LOITER`（GPS 顶风定点）** | 最上档 (`~1951`) = `GUIDED` 程序档
  - **CH6**：最上档 (`<=1250`) = `ARM` 解锁 | 中间/最下档 (`>1250`) = `DISARM` 上锁

### 2.2 无线网络架构（关键经验总结！）
- **严禁再用无线中继模式（Repeater）**：之前 Wavlink 室外 AP 配成 `Repeater Mode` 桥接手机热点 `hddjp`（同信道 6）时，Proxy-ARP 将多船 MAC 改写为同一虚 MAC `86-3f-5d-84-85-5e`，导致 3 分钟内必现 `56%` 丢包与 `1600–4500 ms` 卡死。
- **当前已改为独立路由模式（`Mesh Router Mode`）**：
  - 路由器：Wavlink 室外 AP（管理地址 `http://192.168.30.1`，MAC `80:3F:5D:84:85:5C`），工作在 **`Mesh Router Mode`**（不插 WAN 网线即可独立发 DHCP，网段 `192.168.30.0/24`）；
  - Wi-Fi 名称：`hddjp_EXT2.4G`（2.4G），**实测四船直连延迟 `2–15 ms`、0% 丢包**（Wi-Fi 密码与 SSH 密码请向项目负责人私下获取，不写入仓库）；
  - 岸上电脑联网：电脑 Wi-Fi 专连 `hddjp_EXT2.4G`（`192.168.30.149`），若同时需要外网可用手机 USB 数据线开「USB 网络共享」（独立网卡 `192.168.11.x`），互不干扰。

---

## 3. 已完成并验证的关键修复（2026-12-21 ~ 12-29）

1. **Windows 全面适配**：
   - `tools/fleet_ops.py` 支持 Windows `paramiko` SSH（从本机 `~/.config/usv-formation/deploy.json` 读凭据）；
   - `core/fleet_link.py` 将 Windows `ipconfig` 广播子网探测改为后台异步线程，彻底消除单船离线阻塞 `_rx_loop` 的问题；
   - `core/geofence.py` 修复 `save_json_atomic` 在 Windows 下因临时文件未关闭导致的 `[WinError 32]` 保存围栏失败；
   - 新增 `start_real.bat` / `start_sim.bat` / `start_hitl.bat`。
2. **原地转圈与跟踪平稳化修复**（已通过 45/45 单测 + 5 场景 6-DOF 仿真回归）：
   - 上位机 [config.yaml](config.yaml)：`kp_pos=0.80`、`max_speed_mps=1.15`、`staging_speed_mps=0.55`、`low_battery_v=9.8`、`link_timeout_s=5.0`；
   - [core/formation_controller.py](core/formation_controller.py)：移除编队船间顺时针切向旋涡项（`0.4 -> 0`）、移除威胁时前瞻塌缩、将有效前瞻距离钳位到 `[0.75 m, 1.05 m]`；集结 `STAGING` 增加 `<=0.35 m` 零速停桨 / `>0.50 m` 恢复逼近的迟滞；
   - [onboard/usv_mavros_agent.py](onboard/usv_mavros_agent.py)：空闲待命及 `speed<=0.02` 时发零速零转向 `PositionTarget`（解决 `GUIDED` 空闲自走与集结绕圈）；`DO_CHANGE_SPEED` 改为先发 `GlobalPositionTarget` 再异步调速且仅 ACK 成功后缓存；封死 `hold_pending` 停船空窗期并修复 CH5 人工接管竞态。
3. **四船飞控参数已统一调优并持久化到 FRAM/EEPROM**：
   - **CH5 中档 GPS 顶风定点**：`MODE3=5 (LOITER)`、`MODE4=5 (LOITER)`、`LOIT_RADIUS=0.7`、`LOIT_SPEED_GAIN=0.65`、`LOIT_TYPE=0`（2026-12-21 在 1 号船实测通过）；
   - **防转圈与 USB 高频流**：`SR0_POSITION=10`、`SR0_EXT_STAT=5`、`SR0_RC_CHAN=5`、`SR2_POSITION=10`、`SR2_RC_CHAN=5`、`WP_RADIUS=0.35`、`WP_PIVOT_ANGLE=55`、`WP_PIVOT_RATE=45`；
   - **油门软启动防电池压降与晃动**：`MOT_SLEWRATE=60`、`MOT_THR_MAX=75`、`ATC_ACCEL_MAX=0.65`、`ATC_STR_RAT_MAX=45`。
4. **防误触发急停与可观测性增强**：
   - 运行期传感器新鲜度放宽至 `4.0 s`（起航前体检仍严格 `fc<=2.5s / gps,hdg<=2.0s / rtt<=600ms`）；
   - 电池压降增加 `3.0 s` 去抖（`<9.2V` 立即停，`9.2~9.8V` 持续 `>=3s` 才停，消除起步大电流压降误杀）；
   - `PAUSED_BY_RC` 暂停事件现在会明确打印触发船号及 `mode/armed/ch5/ch6`；
   - `core/fleet_link.py` 修复 `SERVO3` 右桨 PWM 采集（`pwm_r` 不再为 `0`）。

---

## 4. 当前待办与已知问题（下一次接手优先看这里！）

**v6 出航前待核验**　坐标固定为 ENU 向东航道。外框为 [0,25] × [-4,4] m，内缩 0.5 m，锁定时忽略历史围栏与原点。须实测原点和航道方向。质心从 2.50 m 到 21.95 m，领船终点为 23.20 m，标称 36 s，在线超时 44 s。三船初始航向、位置、航速和停车余量均通过捕获检查后才可启动。单船停桨锁存后不会为补偿位置误差而倒追。出现 ABORTED、TIMEOUT、UNRECOVERED 时检查记录及 HOLD 回执，再停止复位。

**辨识仍待现场完成**　复核四船实际 45°/s 限幅，特别是 4 号船。按 `tools/v6_day1_identify.py --help` 分船采集静态、四档阶跃、转向、制动至停止及三档尾流错位 CSV。辨识量 d0 表示秒级传输延迟，D0 表示三角形边长。配置中的跟踪、通信、入侵船加速度、侧滑及制动参数均为仿真假设。双门控仿真用速度斜坡近似油门响应。非凸走廊工具仅供几何检查，在线模式限定上述矩形。刚性及等比对照保持固定朝向。

> **2026-12-28 晚户外测试最新状态**：2 号船（`usv3`）、3 号船（`usv1`）、4 号船（`usv2`）在户外全部稳定在线（`5–18 ms`，**0% 丢包**，**24 颗星 / HDOP 0.6–0.7**），其中 2 号船、3 号船已完成 QGC 航向实测确认无误。

1. **【P0】1 号船（`usv0`, `dc-4a-9e-e0-1f-42`）两项硬件排查**：
   - **户外不入网问题**：2026-12-28 20:16 室内正常连在 `192.168.30.221`（`1.2 ms`），搬到户外重启后全网段 254 IP 扫描均不可见，但 NX 绿灯和风扇均在运行。重点排查：① 用网线直连 1 号船 NX 网口看 `dmesg / nmcli`；② 检查 NX 内部 M.2 无线网卡的 **IPEX 小铜扣天线** 是否松脱（历史上 1 号船水上信号一直垫底）。
   - **UM982 主天线 `ANT1` 复测**：2026-12-21 通过 Pixhawk `SERIAL_CONTROL` 透传抓到 1 号船 UM982 从天线 `ANT2` 正常出坐标而主天线 `ANT1` 为 0 星；用户对调船头/船尾黑色短圆柱天线后，2026-12-28 室内已重新冒出 `3–6 颗星`，但尚未在户外复核是否恢复 24 颗星 + 双天线航向。
2. **【P0】4 号船（`usv2`）关闭 QGC 推流**：
   - 2026-12-28 测航向时将 4 号船 `/etc/usv_mavros.conf` 设为了 `GCS_URL="udp://@192.168.30.149:14550"`（2、3 号船已改回 `""`）。**下次编队前必须先把 4 号船的 `GCS_URL` 改回 `""` 并重启 `usv-mavros` + `usv-formation-agent`**；同时核实 4 号船的 `hddjp_EXT2.4G` 自动连接优先级为 `yes / 100`（并关闭 `hddjp_EXT5G` 自动连接）。
3. **【P1】四船统一推送 `3.5 s` 看门狗新版代理**：
   - 仓库内 `onboard/usv_mavros_agent.py` 已将默认看门狗从 `2.0 s` 放宽至 `3.5 s`，但尚未部署到实船（实船目前运行的是 `2.0 s` 版本）。待四船开机且未解锁时运行一次 `python tools/deploy.py` 即可 15 秒全队同步。
4. **【P2】Wavlink 路由器无线信道优化**：
   - 当前 `hddjp_EXT2.4G` 运行在 2.4G **信道 6**（周围校园网多集中在信道 1 和 6），方便登录 `http://192.168.30.1` 时建议将 2.4G 信道固定为干扰更少的 **信道 11**，并关闭路由器 5G 广播。

---

## 5. 新协作者 / 新电脑 3 分钟上手步骤

```powershell
# 1. 克隆私有仓库
git clone <你的 GitHub / Gitee 私有仓库 URL>
cd usv_formation

# 2. 安装 Python 依赖 (建议 Python 3.9 ~ 3.11)
pip install -r requirements.txt

# 3. 配置本机 SSH 凭据（仅实船部署/诊断时需要，勿提交到仓库）
# 复制 deploy.json.example 到 ~/.config/usv-formation/deploy.json 并填入各船密码

# 4. 跑完 45 项离线单测 + 5 场景 6-DOF 仿真回归
$env:PYTHONPATH = "$PWD;$PWD\tests"
python -m unittest tests.test_safety tests.test_routes -v

# 5. 启动纯仿真体验 (http://127.0.0.1:8091) 或实船地面站 (http://127.0.0.1:8090)
.\start_sim.bat
.\start_real.bat
```

---

## 6. 变更日志（后续每次实验请追加在此）

- **2026-12-21**：4 号船刷官方 ArduRover 4.4.0；完成 Windows 适配、防转圈与平稳控制调优、CH5 中档 `LOITER` 实测、油门软启动与 `SR0` 提频；Wavlink AP 从中继模式切换为 `Mesh Router Mode`（`192.168.30.x`），延迟由 `1600–4500 ms` 降至 `4–9 ms`；通过 Pixhawk 串口透传定位 1 号船 UM982 `ANT1` 主天线故障。
- **2026-12-28**：2/3/4 号船户外验证（`5–18 ms`、0% 丢包、24 星）；完成 2、3 号船 QGC 航向核对；发现 1 号船室内可连户外不入网，待查 M.2 网卡/天线扣。
- **2026-12-29**：清理代码内硬编码密码、内置船端脚本、补齐 `AGENTS.md` / `HANDOFF.md` / `docs/FIELD_SOP.md` / `.gitignore` / `requirements.txt`，初始化标准化 Git 协作仓库。


- **2026-12-31** 新增 v6 保距耦合剪切控制器、10 Hz 因果遥测输入、逐船制动及实测复形判据。运行 `.venv/bin/python -B main.py --sim --config config_v6_field.yaml` 进入仿真。运行 `.venv/bin/python -B tools/benchmark_v6_field.py --json records/v6_audit.json` 重做 20 组 6-DOF 对比。离线 pytest 78 项与 80 个子测试通过。种子 1218 的四个耦合剪切场景均完成，船体首摇峰值 34.55°/s，无碰撞或末端反向航点。旧控制器的计时完成状态不代表通过安全判据。刚性与等比在三种对遇场景均中止。
