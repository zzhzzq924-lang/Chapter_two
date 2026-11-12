# 模型与验证器变更

1. `recovery_solver.py`：复用现有可选固定时长区间，按工件聚合并增加工件级 `AddNoOverlap`。
2. `recovery_validation.py`：按实际选中路线和机器分配检查同一工件的 `[start,end)` 区间重叠，报告 `JOB_OPERATION_OVERLAP`。
3. `metaheuristic_decoder.py`：插入式调度同时考虑机器区间和当前工件区间；带起始时间的候选经过独立验证。
4. `cdr_scheduler.py`：统一构造器的时间选择和回溯状态维护工件区间。

这些变更不改变工艺偏序、机器互斥、资格预算或目标函数；不同工件仍允许并行。
