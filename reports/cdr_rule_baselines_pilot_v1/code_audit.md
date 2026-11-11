# 代码审查记录

复用 `j_rqs/recovery_model.py` 的 RecoveryInstance、RecoverySolution、OperationKey 和 RecoveryRoute.precedence_pairs；复用 `j_rqs/recovery_validation.py` 的独立验证器及指标重算。

现有 `recovery_solver.py`、`recovery_local_repair.py` 均为CP-SAT求解/局部修复模块，本CDR路径没有调用它们。新增 `j_rqs/cdr_scheduler.py` 提供统一的纯规则构造器，`j_rqs/cdr_rule_baselines_pilot.py` 负责M03/M06/M08的9次初步验证。

路线、机器和资格均来自RecoveryInstance；没有读取知识图谱、冻结初始解，也没有修改输入实例。
