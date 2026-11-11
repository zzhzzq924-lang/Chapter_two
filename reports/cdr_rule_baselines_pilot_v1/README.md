# CDR2/CDR3/CDR4规则基线初步验证

本目录验证三种确定性组合调度规则：CDR2（SRT+SPTO+SPTM）、CDR3（MRQ+MOR+LUM）和CDR4（MRQ+MWKR+ECTM）。它们针对与KG-ALNS B2相同的RecoveryInstance，联合决定路线、机器、资格恢复和开始时间，以字典序目标 `(Cmax, recovery_count)` 构造可行解。

本轮只运行 KG_MED_M03、KG_MED_M06、KG_MED_M08 三个实例，共9次规则构造；每个实例/算法重复构造一次用于确定性一致性检查。CDR是纯规则构造算法，不调用CP-SAT，不使用冻结初始解，也不应将其毫秒级构造时间直接解释为180秒ALNS预算下的求解效率。

## 结果

| 实例 | CDR2 Cmax/恢复数 | CDR3 Cmax/恢复数 | CDR4 Cmax/恢复数 |
|---|---:|---:|---:|
| KG_MED_M03 | 191 / 3 | 75 / 3 | 69 / 3 |
| KG_MED_M06 | 174 / 3 | 85 / 3 | 67 / 3 |
| KG_MED_M08 | 97 / 3 | 59 / 3 | 53 / 3 |

9/9 行均构造成功，9/9 行通过独立验证，9/9 行满足恢复预算；三种规则在相同实例上重复构造的路线、机器、资格和时序结果均一致。详细路线、机器分配、耗时和规则决策统计见 `pilot_results.csv`、`validation_report.json` 和 `summary.json`。

## 规则与约束

详见 `algorithm_definitions.md`。统一构造器复用RecoveryRoute.precedence_pairs处理一般DAG，按最早合法开始时间排程，并在资格预算导致后续不可行时使用有界确定性回溯。
