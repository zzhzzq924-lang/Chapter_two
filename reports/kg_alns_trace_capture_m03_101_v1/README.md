# M03/101 KG-ALNS完整搜索Trace补采

本实验只运行 `KG_MED_M03 / seed101` 两次：KG-ALNS B1 与 Random-ALNS。两次使用同一份冻结初始解、180秒搜索上限、2秒局部修复上限、10000次最大迭代和1个CP-SAT worker。除导出内存中的 `result.trace`、`result.weight_history`、`result.operator_stats`、`result.final_weights` 外，没有改动算法逻辑。

## 运行结果

| 算法 | 最终目标 | 迭代数 | Best更新数 | 原解返回数 | 独立验证 | 总时间(s) |
|---|---:|---:|---:|---:|---|---:|
| KG-ALNS B1 | `(58, 3)` | 103 | 2 | 101 | True | 180.027 |
| Random-ALNS | `(54, 3)` | 101 | 7 | 94 | True | 180.028 |

两次均从同一冻结初始解开始，初始解SHA-256为 `f0eb0ad9180b92ebdc635be17daeab2015398c09a4ad506013c47c2dd376b6de`。完整嵌套Trace、权重历史、算子统计和最终权重只保存在本地 `work/kg_alns_trace_capture_m03_101_v1/runs.jsonl`。

## 字段与统计边界

每次迭代的基础字段、`selected_jobs`、奖励、接受状态、当前/Best前后目标、实际决策变化和时间字段均直接来自 `run_kg_alns()` 返回的内存Trace。`kg_joint` 的模式、动作排名/得分、评分时间、动作/掩码生成时间和掩码审计字段也直接保留。

`operator_statistics.csv`按Trace逐次记录统计调用、可行候选、原解返回、当前解严格改善、Best更新、路线/机器/资格变化及时间均值。其中 `machine_changes` 读取 `actual_decision_changes.assignment_changes`；`selection_time_s` 是算法现有的“选择阶段至修复完成”计时，报告同时给出 `average_pure_selection_time_s = selection_time_s - repair_time_s`，不能把原字段直接解释为纯选择耗时。`neighborhood_overlap.csv`只计算工件集合重复和Jaccard；相同工件集合不等于相同搜索状态，kg_joint的精确掩码单独标记为 `exact_mask`。`weight_dynamics.csv`来自内存权重历史，不根据最终权重反推趋势。`trace_comparison.csv`保存60/120/180秒真实best-so-far检查点及最终汇总。

## 七算子统计

KG-ALNS的103次迭代全部产生可行候选。逐算子调用、原解返回率和Best更新率如下：

| 算子 | 调用 | 原解返回率 | 当前解严格改善 | Best更新 | 平均修复(s) | 平均迭代(s) |
|---|---:|---:|---:|---:|---:|---:|
| random | 17 | 100.00% | 0 | 0 | 2.0261 | 2.0301 |
| critical_path | 15 | 93.33% | 1 | 1 | 1.9370 | 1.9409 |
| bottleneck_machine | 15 | 100.00% | 0 | 0 | 2.0265 | 2.0304 |
| qualification_shared | 16 | 100.00% | 0 | 0 | 2.0261 | 2.0301 |
| recovery_budget | 13 | 92.31% | 1 | 1 | 2.0261 | 2.0300 |
| fusion | 12 | 100.00% | 0 | 0 | 2.0260 | 2.0301 |
| kg_joint | 15 | 100.00% | 0 | 0 | 0.0892 | 0.1809 |

Random-ALNS的101次迭代全部可行，原解返回率为 `94/101=93.07%`，当前解严格改善7次、Best更新7次，平均修复1.7811秒、平均迭代1.7825秒。KG-ALNS只有2次Best更新（critical_path 1次、recovery_budget 1次），累计Cmax降低8；Random-ALNS有7次Best更新，累计Cmax降低12。

## 邻域重叠

KG-ALNS的103次调用产生34个不同工件集合，重复观察69次，相邻调用Jaccard平均值为 `0.6661`。其中 `critical_path` 15次/5个集合，`bottleneck_machine` 15次/3个集合，`qualification_shared` 16次/4个集合，`recovery_budget` 13次/5个集合，`fusion` 12次/5个集合，`kg_joint` 15次/3个集合。算子间平均Jaccard最高的两组为 `bottleneck_machine–fusion=0.7919` 和 `qualification_shared–recovery_budget=0.7615`。

Random-ALNS的101次随机调用产生99个不同工件集合，重复观察2次，相邻调用Jaccard平均值为 `0.3787`。这些数字只描述工件集合，不证明真实调度状态或变量释放范围重复；kg_joint仍使用精确掩码。

## 自适应权重与 kg_joint

KG-ALNS最终权重/选择概率为：`fusion=1.6592/0.2340`、`bottleneck_machine=1.2404/0.1767`、`qualification_shared=1.1844/0.1691`、`recovery_budget=0.9993/0.1438`、`critical_path=0.9121/0.1318`、`kg_joint=0.5721/0.0854`、`random=0.3811/0.0592`。权重历史共20个更新点，完整变化见`weight_dynamics.csv`。

本次15次kg_joint调用中，A模式8次、B模式7次；15次均为`OPTIMAL`、掩码审计`APPLIED`、候选可行，但15次均返回当前结构，未发生路线、机器或资格结构变化。平均评分耗时0.0460秒，动作生成0.0178秒，掩码生成0.0694秒，修复0.0892秒，迭代总耗时0.1809秒。就该次运行而言，kg_joint主要耗时不是CP-SAT修复，而是选择/掩码适配层；但这是单实例单种子证据。

## 与Random-ALNS的直接差异

Random-ALNS最终为 `(54,3)`，KG-ALNS B1为 `(58,3)`，两者均独立验证通过且恢复资格数均为3。60/120/180秒best-so-far分别为：KG-ALNS `(58,3)/(58,3)/(58,3)`，Random-ALNS `(54,3)/(54,3)/(54,3)`。该结果显示本次固定状态下Random-ALNS的Best更新次数和最终Cmax更好，但不能外推为全数据集结论，也不能单独证明原因是邻域选择、权重机制或CP-SAT效率。

## 诊断边界

本次是单实例、单种子的Trace补采。即使观察到算子差异，也不能外推到全部32组或整个数据集；随机种子相同也不意味着KG-ALNS与Random-ALNS拥有相同随机轨迹。所有结论仅基于本次两条真实Trace。
