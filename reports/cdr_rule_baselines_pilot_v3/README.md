# CDR2/CDR3/CDR4规则基线修正验证

本目录记录三种确定性组合调度规则：CDR2（SRT+SPTO+SPTM）、CDR3（MRQ+MOR+LUM）和CDR4（MRQ+MWKR+ECTM）。它们联合构造路线、机器、资格恢复和开始时间，以字典序目标 `(Cmax, recovery_count)` 输出可行解。

本轮仅构造 KG_MED_M03、KG_MED_M06、KG_MED_M08 的9组结果。CDR不调用CP-SAT，不使用冻结初始解；构造耗时不能与180秒ALNS搜索预算直接比较。

## 修正后结果

| 实例 | 算法 | Cmax | 恢复资格数 | 构造时间（秒） |
|---|---|---:|---:|---:|
| KG_MED_M03 | CDR2 | 153 | 3 | 0.011083 |
| KG_MED_M03 | CDR3 | 67 | 3 | 0.013587 |
| KG_MED_M03 | CDR4 | 66 | 3 | 0.030362 |
| KG_MED_M06 | CDR2 | 191 | 3 | 0.045553 |
| KG_MED_M06 | CDR3 | 82 | 3 | 0.060382 |
| KG_MED_M06 | CDR4 | 62 | 3 | 0.091396 |
| KG_MED_M08 | CDR2 | 57 | 3 | 0.037636 |
| KG_MED_M08 | CDR3 | 54 | 3 | 0.096767 |
| KG_MED_M08 | CDR4 | 52 | 3 | 0.160716 |

全部成功行均通过独立验证器和恢复预算检查。详见 `pilot_results.csv`、`validation_report.json`、`summary.json` 和（若提供PR #18基线）`comparison_to_pr18.csv`。

## 规则与约束

详见 `algorithm_definitions.md`。统一构造器以 RecoveryRoute.precedence_pairs 处理一般DAG，采用最早可行时间插入式串行调度，并保留有界确定性回溯。
