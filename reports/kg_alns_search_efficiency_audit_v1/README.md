# 七算子 KG-ALNS 搜索效率只读审计

## 审计范围

本轮只读取已有 180 秒实验记录，不运行 ALNS 或 CP-SAT，不修改正式算法、评分权重、修复时间和历史实验文件。

实际读取的原始文件为：

- `work/kg_alns_comparison_180s_v1/runs.jsonl`
- `work/kg_alns_comparison_180s_extend_v1/runs.jsonl`
- `reports/kg_alns_comparison_180s_v1/README.md`
- `reports/kg_alns_comparison_180s_v1/comparison_results.csv`
- `reports/kg_alns_comparison_180s_v1/experiment_protocol.json`
- `reports/kg_alns_comparison_180s_v1/validation_report.json`

共读取32条运行记录：KG-ALNS-B1、Ordinary-ALNS、Random-ALNS和CP-SAT各8条。输入文件SHA-256见`experiment_protocol.json`，源记录验证标记和预算检查见`validation_report.json`。

## 数据可用性

`runs.jsonl`没有逐迭代`trace`字段，也没有逐次`selected_jobs`、候选修复状态、当前解前后目标、实际决策变化、算子权重、选择概率或`operator_stats`。因此本轮不生成`operator_statistics.csv`、`neighborhood_overlap.csv`、`weight_dynamics.csv`或`phase_statistics.csv`，也不报告这些缺失指标的伪造数值。

可可靠使用的字段是：最终目标、恢复资格数、状态、耗时、迭代总数、输入哈希、`best_updates`事件和ALNS的60/120/180秒best-so-far检查点。CP-SAT的三个中间检查点在原记录中明确为`N/A_CP_SAT_intermediate_not_exposed`。

## 最终汇总

| 算法 | 平均Cmax | 平均恢复资格数 | 平均迭代数 | 平均搜索时间(s) | Best更新事件数 |
|---|---:|---:|---:|---:|---:|
| CP-SAT | 50.00 | 3.00 | N/A | 180.0425 | 0 |
| Ordinary-ALNS | 48.25 | 3.00 | 93.25 | 180.0376 | 46 |
| Random-ALNS | 47.25 | 3.00 | 96.625 | 180.0373 | 43 |
| KG-ALNS-B1 | 49.625 | 2.875 | 102.625 | 180.0365 | 37 |

KG-ALNS相对Random-ALNS的8组字典序配对为：KG胜1、平1、Random胜6。逐组结果保存在`diagnostic_summary.json`的`kg_vs_random_pairwise`中。

## KG-ALNS已保存的Best更新事件

以下是`best_updates`中记录的事件数，不是算子调用次数：

| 算子 | Best更新事件数 |
|---|---:|
| random | 6 |
| critical_path | 5 |
| bottleneck_machine | 4 |
| qualification_shared | 5 |
| recovery_budget | 5 |
| fusion | 6 |
| kg_joint | 6 |

这些数字只能说明事件被记录到Best更新序列中，不能计算原解返回率、算子调用率或单位调用收益。原因是每次调用的记录不存在。

## 收敛检查点

8组KG-ALNS的平均Cmax检查点为：60秒 `50.50`、120秒 `49.875`、180秒 `49.625`。Random-ALNS分别为 `47.75`、`47.75`、`47.25`。这些值来自各自180秒运行内保存的best-so-far记录，不是由独立60秒实验拼接而成。

## 四个核心问题

### 问题1：是否存在大量重复或高度相似的工件邻域？

当前无法判断。缺失逐次`selected_jobs`和完整当前解哈希，不能计算工件集合重复率、Jaccard相似度或真实状态-邻域重复率。M03/101的局部诊断也仅覆盖固定S0/S1，不替代8组完整Trace。

### 问题2：哪些算子真正产生Best改善？

只能回答已保存的Best更新事件：KG-ALNS的更新事件分布为 random 6、critical_path 5、bottleneck_machine 4、qualification_shared 5、recovery_budget 5、fusion 6、kg_joint 6。由于没有算子调用分母和逐次候选记录，不能计算Best更新率，也不能判断哪些算子消耗时间却贡献较少。

### 问题3：自适应权重是否减少低收益算子的使用频率？

无法判断。记录中没有`weight_history`、逐次`operator_weight`或选择概率。不能根据最终Cmax、Best更新次数或最终权重缺失情况反推权重机制。

### 问题4：性能不足更可能属于哪类原因？

基于当前数据只能给出以下证据边界：

- A 邻域多样性不足：未验证，因缺少`selected_jobs`。
- B 权重分配不合理：未验证，因缺少权重历史和算子调用记录。
- C `kg_joint`计算开销较高：未验证，因缺少逐次评分、动作生成和修复耗时；已有记录只有总运行时间。
- D CP-SAT修复效率不足：未验证，因缺少每次局部修复状态和耗时；M03/101局部诊断中的10秒额外改善只是一组局部证据，不能外推到整体实验。
- E 当前数据无法确定：这是本轮整体机制归因的结论。

已确认的事实是：8组中KG-ALNS平均Cmax为49.625，Random-ALNS为47.25；KG相对Random为1胜、1平、6负；两者平均搜索时间均约180秒；全部32条源记录的独立验证标记通过且恢复数满足预算。

## 最小补充证据建议

若要回答邻域重复、原解返回率、权重动态和逐算子修复效率，下一步只需在不改变算法行为的前提下保存逐次结构化Trace：运行ID、迭代、算子、selected_jobs、选择/评分/修复耗时、solver status、candidate/current/best目标、best_updated、实际路线/机器/资格变化、算子权重与概率。该建议不是本轮实现，也没有重新运行实验。

本报告属于已有结果的只读审计，不构成完整算法性能或因果结论。
