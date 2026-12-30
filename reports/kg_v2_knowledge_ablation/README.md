# KG-V2 整体知识引导机制三级消融实验

本目录保存Z1—Z9、seed101—105、B=1的三级消融结果。历史Full与NoJoint记录各45条，只读复用。新增ALNS-Base正式运行45条，全部任务结束后生成完整统计报告。

|设置|ALNS-Base|NoJoint|Full|
|---|---|---|---|
|邻域算子数|3|6|7|
|random、critical_path、bottleneck_machine|启用，仅调度信息|启用|启用|
|qualification_shared、recovery_budget、fusion|禁用|启用|启用|
|kg_joint|禁用|禁用|启用|
|compute_associations|False|True|True|
|搜索预算|180秒|180秒|180秒|
|局部修复|2秒、workers=1|相同|相同|
|最大迭代|10000|10000|10000|
|奖励模式|informative_reward|相同|相同|
|自适应权重|启用，更新周期5、reaction_factor=0.3|相同|相同|
|随机探索概率|0.05|相同|相同|
|接受机制|原字典序评价与模拟退火接受|相同|相同|
|初始温度Cmax/恢复数、冷却率|10/1、0.97|相同|相同|
|B2多样性控制|启用|相同|相同|
|初始解|同一冻结Deterministic-ECT-Initial|相同|相同|
|约束和目标|原CP-SAT工件与机器互斥模型，lexmin(Cmax,Nrec)|相同|相同|
|普通邻域的路线与机器选择|选中工件全部合法选择|相同|相同|
|普通邻域的资格变量|全部可调，允许额度内替换|相同|相同|
|时序|global_resequence|相同|相同|

Base复用主循环、普通工件修复、奖励、接受与多样性控制。仅从原决策关联模块复用关键路径与机器负荷计算函数，不构建资格或预算关联，也不访问图谱推荐联合动作。使用同一初始解和随机种子不代表三个版本具有相同的随机轨迹。

## 入口及溯源

- 原Full配置来自work/zenodo_ipps_case/stage2/run_nine_formal.py的cfg。
- 原NoJoint配置来自work/zenodo_ipps_case/stage2/run_baseline_comparison.py的kgcfg。
- Base配置在j_rqs/kg_v2_ablation.py的base_config中从kgcfg派生，逐字段验证只有enabled_operators与compute_associations不同。
- 基线为PR #32的074d5992e23359a80e49a2f8d3ec206552057026，与PR #31的j_rqs实现一致。
- 新增实验源码冻结提交为2c6255e，完整SHA及所有j_rqs文件SHA256见运行manifest和09_validation_report.json。
- 最终提交包含追加测试和报告，不改变正式求解时冻结的算法源码。

普通修复见j_rqs/recovery_local_repair.py的generate_neighborhood_candidate，采用released_jobs、fixed_recovery=None和global_resequence。未更改CP-SAT模型、约束、资格预算或字典序目标。

## 文件与复现

01配置，02历史核查，03新增原始逐次记录，04合并记录，05实例统计，06改善率，07配对比较，08算子统计，09独立验证及溯源，10统计检验，11论文表格，12中文报告，13均值±样本标准差表。solutions保存45份完整新方案。完整Trace保留在本地work/kg_v2_knowledge_ablation/traces。

运行命令如下。

    python -B -m j_rqs.kg_v2_ablation audit
    python -B -m j_rqs.kg_v2_ablation run
    python -B -m j_rqs.kg_v2_ablation summarize

run串行执行并逐次刷新落盘。恢复时核对输入、参数与源码，跳过已有验证通过的任务。源码校验不一致时停止，避免混合版本。历史运行环境与并发未完整记录，墙钟时间的跨批次比较存在限制。

## 测试已知问题

新增9项测试和恢复模型10项测试共19项通过。相关45项回归43项通过、2项ERROR，名称如下。

- tests.test_knowledge_neighborhoods.AssociationAndNeighborhoodTests.test_critical_path_supports_partial_order_and_multiple_paths。旧手工解包含同工件工序重叠，出现JOB_OPERATION_OVERLAP。
- tests.test_kg_alns.KGALNSTests.test_partial_order_route_remains_valid。旧手工初始解被当前工件互斥验证器拒绝，出现external initial solution failed validation。

在074d599未修改的独立基线工作区运行上述两项，重现完全相同的错误。没有改写旧测试预期或放宽验证器。新增2项纯统计测试未调用CP-SAT。
