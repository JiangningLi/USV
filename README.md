# USV STF v2 · 多无人艇受限航道通航

三艇与五艇共用一套因果通航规划接口。研究问题是来船信息逐步到达时，编队何时能通过、何时必须换侧、何时应提前等待。第一层输出带时间的参考，第二层用欠驱动双桨模型执行。详细背景见[研究方向](usv_stf_v2/docs/research_direction.md)。

**状态为暂停开发的交接快照。** 已有理论原型、规划器、三自由度仿真器和六个基线实现。基线验证尚无完整归档，禁止据此宣布测试通过、优于基线或实艇安全。接手请先读[中文交接文档](HANDOVER.md)。

## 获取本分支

本分支保存研发快照。仓库的 main 分支保留原实艇工程。子模块固定到该工程的历史提交，检出时请保留分支名和递归选项。

```bash
git clone --branch usv-stf-v2 --recurse-submodules https://github.com/JiangningLi/USV.git usv-stf-v2
cd usv-stf-v2
```

## 快速自检

从本仓库根目录执行，使用 Linux、Python 3.11 和支持 C++17 的 g++。第一条校验只需 Python 标准库，离线可用。

```bash
python3.11 -B verify_migration.py
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -B -m usv_stf_v2.experiments.manifest
.venv/bin/python -B -m pytest --collect-only -q -p no:cacheprovider usv_stf_v2/tests
```

恢复开发后再执行回归测试。只在需要离线接口核查时初始化 [USV 实艇接口子模块](https://github.com/JiangningLi/USV/tree/2773b465efd4029819ad52ddbd00bbd1b7cc6a15)。

```bash
git submodule update --init --recursive
.venv/bin/python -B verify_migration.py
```

## 阅读路径

- [总计划](usv_stf_v2/MASTER_PLAN.md) · [决策记录](usv_stf_v2/DECISIONS.md) · [遗留问题](usv_stf_v2/REVIEW_ISSUES.md)
- [文献矩阵](usv_stf_v2/literature/literature_matrix.csv) · [创新边界](usv_stf_v2/literature/novelty_audit.md) · [历史工程审计](usv_stf_v2/audit/project_audit.md)
- [数学描述](usv_stf_v2/theory/mathematical_formulation.md) · [理论证明](usv_stf_v2/theory/theoretical_analysis.md) · [CFP 源码](usv_stf_v2/src/cfp)
- [实验协议](usv_stf_v2/experiments/experiment_protocol.md) · [基线协议](usv_stf_v2/baselines/baseline_protocol.md) · [工程接口](usv_stf_v2/engineering/unified_interface_spec.md)

本分支含尚未发表的研究材料与历史路径记录。第三方资料的授权见[交接文档](HANDOVER.md#第三方资料)。
