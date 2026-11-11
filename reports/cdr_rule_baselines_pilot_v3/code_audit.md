# CDR规则构造器审查记录

复用 `j_rqs/recovery_model.py` 的 RecoveryInstance、RecoverySolution、OperationKey 和 RecoveryRoute.precedence_pairs；复用 `j_rqs/recovery_validation.py` 的独立验证器及指标重算。

本轮修正三项：资格状态不再把当前有效与永久不可用混为 `None`；正常成功路径只执行一次完整调度；统一改为最早可行时间插入式串行调度，以允许填补机器空闲区间。

`recovery_solver.py`、`recovery_local_repair.py` 均未由CDR路径调用。路线、机器和资格均来自RecoveryInstance；未读取知识图谱、冻结初始解或修改输入实例。
