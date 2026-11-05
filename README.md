# KG-ALNS研究代码

本项目用于硕士论文KG-ALNS研究，包括工艺知识图谱、候选路线推理、当前调度关联分析、知识引导邻域、资格恢复预算、CP-SAT局部修复和独立可行性验证。

## 目录

- `j_rqs/`保存核心模型、算法与必需辅助模块。
- `tests/`保存基于unittest的测试，其中包含内置合成小实例。
- `work/`同时保存实验入口、构建与验证脚本、配置、实例和历史结果。其中的Python脚本可能被其他研究入口直接导入。
- `outputs/`保存历史输出及报告，需逐项审阅后纳入版本管理。

动态联合动作接口为 `j_rqs.joint_actions.propose_joint_actions`。该接口尚未接入 `kg_alns.py` 的ALNS主循环。精确变量掩码支持已有独立修复验证入口。

## 依赖与测试

开发环境为Python 3.12.10。`requirements.txt`列出从当前候选源码导入关系确认的第三方直接依赖及本机已使用版本。完整环境兼容性仍需在干净环境中验证。

内置合成小实例的最小测试入口为

```powershell
python -B -m unittest tests.test_recovery_model.RecoveryModelTests.test_t1_no_recovery_uses_only_currently_qualified_machine -v
python -B -m unittest tests.test_process_kg_route_reasoning.ProcessKGRouteTests.test_schema_queries_and_export_import -v
```

上述第一个测试会进行小实例求解。完整测试入口为 `python -B -m unittest discover -s tests -v`，部分测试依赖仓库外数据并进行求解。正式实验入口位于 `work/phase5_formal_experiments_v3/run_formal_v3.py`。

## 数据与复现边界

本次首次暂存候选以源码和说明文件为主。KIM02实例、状态池、掩码、完整图谱及历史结果在单独数据审核后纳入。部分源码保留本地绝对路径，原始IPPS/Hurink数据需要另外提供并确认再分发许可。

KIM02资格层包含明确标记的合成资格扩展。由RecoveryInstance导入的图谱关系来源为 `instance_snapshot`。上游Feature、Requirement、Method规则缺失时不会自动重建这些实体。动态恢复决策来自当前调度解。

实验脚本可能要求固定目录结构或拒绝覆盖已有输出。复现实验前需检查输入路径、数据许可、配置和输出目录。
