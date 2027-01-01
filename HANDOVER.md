# 多艇通航项目交接单

2027-01-01 暂停快照。当前工作目录是仓库内的 `usv_stf_v2/`。下文命令均从仓库根运行。项目目标为 Ocean Engineering 论文及可复用的仿真和接口。原计划的进度措辞仅供回溯，恢复时以文件和校验记录为准。

## 先判定当前状态

| 环节 | 已有证据 | 尚未完成或仍须确认 |
|---|---|---|
| 审计与文献 | 历史资产清单、91 条文献记录、独立创新审计 | 阅读深度见矩阵，不能把元数据条目算作已读全文 |
| 理论 | Route II、因果树与通航见证，存档记录 16/16 组 | 原型时间与 Lean 覆盖范围不能替代生产版闭环性能 |
| 仿真与基线 | 共享仿真器、六个基线、冻结验证名单及 27 个源码哈希 | 仅有 baseline_validation/freeze.json。没有完整 episodes.csv、summary.json、sha256.json，不能认定调优完成 |
| CFP 核心 | planner、witness、tracker、adapter 和测试源码 | 迁移时仅收集 113 项测试。全量通过情况、P95/P99、与基线同预算公平性待验证 |
| 工程验证 | Gazebo 离线探针、三路示例视频与轨迹 | 仅为平台可行性证据。完整 CFP 的三艇和五艇独立物理验证、实艇验证未完成 |
| 投稿 | 方法、伪代码、对抗例和实验方案 | 正式封存评测、消融、鲁棒性、论文及配套补充材料仍待完成 |

## 恢复开发的顺序

1. 先按 [README](README.md) 核对快照和测试收集。遇到哈希差异先比对来源，禁止重新生成冻结清单来掩盖差异。在新分支记录修订，原始交接快照保留不变。
2. 在 Linux 环境运行下面的离线回归。若调用编译器失败，检查 g++ 与可写的 sim/.build 目录。理论校验的可选参数 `--lean` 需要 Lean 4.19.0 和同版本 mathlib。默认检查使用已有证据。原机 PyTorch 为 2.6.0+cu124，requirements.txt 记录直接依赖，未锁定 CUDA 驱动及全部间接依赖。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -v usv_stf_v2/tests
.venv/bin/python usv_stf_v2/theory/verify_theory.py
```

3. 先查是否另有完整验证归档。若无，按原网格在新目录重启验证。启动器要求目录不存在，不能在半成品目录上直接续跑。下列三条依次执行，任一失败立即停下核查。保留原冻结文件、失败日志和新运行时间，不要择优挑选重复批次。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=local-runs/validation-01
.venv/bin/python -m usv_stf_v2.experiments.tune_baselines --jobs 4 --out "$OUT"
.venv/bin/python -m usv_stf_v2.experiments.tune_baselines --verify --out "$OUT"
.venv/bin/python -m usv_stf_v2.experiments.tune_baselines --replay --jobs 4 --out "$OUT"
```

4. 核对 144 个开发样本和 144 个验证样本的用途。验证集由 6 个种子跨 12 类场景、两种规模构成。按协议只在验证集确定参数。冻结实现、对照名单、时间预算和入选配置后才允许使用 2,304 个测试样本。测试清单文件 SHA-256 为 `ea56d309f5f3b3b4169d00fcd123a3dada445516014d3b2b7f0b253a3a0c3b35`。不要执行 manifest 的 --create。local-runs 默认不提交，正式封存时需另行归档结果和校验清单。
5. 分开报告已知来船轨迹的解析界、仅使用已收报文的在线决策和闭环物理结果。保留固定 40° 巡航反例、拒行后碰撞、超时和未决输入。统计使用共同时间前缀、各自终点、存活与进度，保留首撞和两组 Holm 校正。禁止把无碰撞等同于任务完成。
6. 确认统一接口与三艇、五艇执行一致后，再开展独立 Gazebo 验证。按 [平台说明](usv_stf_v2/engineering/platform_feasibility.md) 准备 ROS Noetic、Gazebo Classic 和隔离环境。Rover 4.4.0 的两个 SIM_JSON 文件按[接口说明](usv_stf_v2/engineering/unified_interface_spec.md)另行准备，脚本校验原始哈希。不要绕开网络隔离，不要连接真实硬件。

## 快照边界与恢复

- 完整保留本次研发目录的源码、冻结清单、验证起点、审计记录、文献资料、工程探针与证据。排除本机编译缓存、锁、虚拟环境和 Python 缓存。旧文档内 /home/tourlean/whk_aaa/ 是原机工作区前缀。历史目录索引包含未随仓库复制的路径。
- oe_v65/results 保留 route_benchmark 直接使用的 3 个输入和 verification_results 记录的 8 个审计输入。其余旧稿、pi_mawm、历代训练输出和旧工程工作区没有整体上传。它们保持原位，历史清单见 [asset_inventory.csv](usv_stf_v2/audit/asset_inventory.csv)。
- USV_v4_field 为独立 Git 子模块，固定到 2773b465efd4029819ad52ddbd00bbd1b7cc6a15。GitHub 的源码 ZIP 不包含该子模块内容。离线交接时把两个 .bundle 放在同一目录，依次执行下列命令。恢复后如需联网同步，先把本地 bundle 远端改回授权的远端地址。

```bash
git clone -b main usv-stf-v2.bundle recovered
git clone -b main USV_v4_field.bundle recovered/USV_v4_field
cd recovered
python3.11 -B verify_migration.py
```

- SNAPSHOT.sha256 是交接时的逐文件摘要。完整性检查只证明文件一致。新开发故意改动文件后，应在原始交接提交上重新核验。

## 第三方资料

baselines/tmp/pdfs 保存两篇原文、抽取文本和局部截图。原文版权归相应作者所有，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 保留署名。文本提取与图片裁切仅供公式核对。

- Sun, Xue, Pan, Liu & Li, [Hybrid Obstacle Avoidance Algorithm Based on IAPF and MPC for Underactuated Multi-USV Formation](https://doi.org/10.3390/jmse13081436).
- Liu & Zhang, [Safe Guidance Strategy for Affine Formation Manoeuvre of ASVs Using the Interference Vector Method](https://doi.org/10.3390/jmse14040341).

文献检索缓存和其他第三方内容沿用各自许可。未替作者授予仓库开源许可。对外公开前应另行审查论文版权、个人路径、地理信息和实艇配置。
