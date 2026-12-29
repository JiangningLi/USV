# 多船 HITL 硬件在环 & 3D 水动力学联合仿真使用指南

本工程现在原生支持 **3 种运行模式**（同一套上位机、同一套 60s 编队算法与避障控制器，零冲突无缝切换）：

## 1. 本地 6-DOF 3D 水动力学仿真 (`./start_sim.sh`)
- 内置 **Fossen 6-DOF 非线性水动力学模型**（刚体+附加质量、科氏向心力、线性/二次阻尼、双桨差速推力滞后）+ **3 谐波 3D Gerstner 波浪场**（实时横摇 Roll / 纵摇 Pitch / 升沉 Heave + 侧滑 Sway）。
- 打开 http://127.0.0.1:8090 点击地图右上角 **「🧊 3D 水动力学」** 即可 60fps 实时查看 3D 湖面波浪与 4 艘双体船（支持跟拍/俯瞰/1号船视角切换、实时切换平静/轻浪/中浪/大浪）。

## 2. 四船真机 HITL 硬件在环 (`./start_hitl.sh`) — **最稳妥的室内下水前演练**
### 室内安全准备（务必执行！）
1. **物理断开 4 条船的电调主动力电（或拆桨）**，仅保留 Jetson 与 Pixhawk 的 5V/USB 供电，确保螺旋桨绝对不会转动。
2. 4 条船开机自动连上 `豪大大鸡排_EXT5G`，自动拉起 `usv-mavros.service` 与 `usv-formation-agent.service`。
3. 在 Mac 上运行：
   ```bash
   cd /Users/wanghongkun/无人船编队/usv_formation
   ./start_hitl.sh
   ```
### 硬件在环闭环验证流程
- 打开 http://127.0.0.1:8090，顶部徽章显示 **`HITL 硬件在环`**，切到 **「🧊 3D 水动力学」** 视图；
- 拨动 **1 号船真实物理遥控器** `CH5 → STEERING`、`CH6 → 最上档解锁`，直接推物理遥控摇杆 `CH1/CH3` 在 3D 湖面手动开一圈示教电子围栏 → 一键适配 60s 长轨迹；
- 4 把真实遥控器全部拨到 `CH5 → GUIDED` + `CH6 → 解锁`，点击 **「🚀 集结并启动」**：Mac 经真实 5GHz Wi-Fi 向 4 条真船下发 `goto_global` + `DO_CHANGE_SPEED`，同时 6-DOF 水动力学引擎驱动 3D 船体避障航行；
- 中途任意拨动某把真遥控器的 `CH5` 或 `CH6` 上锁，验证整队立即 `PAUSED_BY_RC` 保护暂停并语音播报！

## 3. 外接 Ubuntu Gazebo / VRX 专业仿真桥接 (`sim_bridge/gazebo_vrx_bridge.py`)
若后续在 Ubuntu 台式机/工作站上运行 Gazebo + VRX / ArduPilot Multi-SITL，只需在 Ubuntu 端为每艘船启动：
```bash
python3 gazebo_vrx_bridge.py --boat-id usv0 --ns /usv0 --gcs-host <Mac_IP> --listen-port 15100
python3 gazebo_vrx_bridge.py --boat-id usv1 --ns /usv1 --gcs-host <Mac_IP> --listen-port 15101
python3 gazebo_vrx_bridge.py --boat-id usv2 --ns /usv2 --gcs-host <Mac_IP> --listen-port 15102
python3 gazebo_vrx_bridge.py --boat-id usv3 --ns /usv3 --gcs-host <Mac_IP> --listen-port 15103
```
然后在 Mac 上运行 `./start_real.sh` 即可直接对接 Gazebo 仿真船队。
