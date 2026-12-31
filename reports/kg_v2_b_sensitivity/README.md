# KG-V2 资格恢复额度 B 敏感性实验与 M5 资格配置探路报告

本目录汇总了基于冻结基线（PR #35 提交 `e740573`，未修改任何 `j_rqs/` 算法源码）开展的两部分关于资格恢复额度 $B$ 的实验数据、脚本与分析，供独立核查。

---

## 目录结构

- `orig_b_sensitivity/`：原 Zenodo 资格配置（4 项可恢复资格，`(M5, DRILLING)` 处于永久封锁状态）下的 $B \in \{0,1,2,3,4\}$ 敏感性实验（`Z8`、`Z9`，seed `101–103`，`KG-ALNS Full`，共 30 条记录，其中 $B=1$ 的 6 条只读复用冻结 `formal_b2_B1.jsonl`）。
  - `01_all_records.csv`：30 条逐次记录
  - `02_b_sensitivity_summary.csv`：按实例 × $B$ 汇总表
  - `03_b_sensitivity_report.md`：中文报告
  - `runs.jsonl`：24 条新增原始运行记录
  - `run_b_sensitivity.py`：复现脚本
- `m5_unblocked_pilot/`：将原始 Zenodo 数据中具备钻削能力的 `(M5, DRILLING)` 由“永久封锁”改为“允许恢复”（总可恢复资格变为 5 项，内存重建知识图谱，不修改原实例 JSON）后的探路对比实验（`Z8`、`Z9`，seed `101`，$B \in \{1,2,3,4\}$，`ALNS-Base` vs `KG-ALNS Full`，共 16 条记录）。
  - `pilot_runs.jsonl`：16 条原始运行记录
  - `pilot_summary.csv`：Base vs Full 对比汇总
  - `run_m5_pilot.py`：复现脚本

---

## 一、原配置下的 $B \in \{0,1,2,3,4\}$ 敏感性结果（`orig_b_sensitivity/`）

统一使用冻结初始解 `Deterministic-ECT-Initial`（`recovered=[]`，对所有 $B \in \{0,1,2,3,4\}$ 合法）、180 s 搜索预算、单次局部修复 2 s、`workers=1`、全部经 `validate_recovery_solution` 与 `recompute_recovery_metrics` 独立验证通过。

| 实例 | $B$ | 平均 $C_{\max}$ ± 标准差 (s) | 最小 / 最大 (s) | 平均恢复数 $N_{\text{rec}}$ | 相对 $B=0$ 改善 | 边际改善 (相对 $B-1$) | 主要恢复资格组合 |
|---|---:|---:|---:|---:|---:|---:|---|
| Z8 | 0 | 2398.23 ± 22.69 | 2372.90 / 2416.70 | 0.00 | — | — | `NONE` |
| Z8 | 1 | 2342.83 ± 2.14 | 2341.60 / 2345.30 | 1.00 | +2.31% | +55.40s (+2.31%) | `M8:DRILLING` |
| Z8 | 2 | 2341.60 ± 0.00 | 2341.60 / 2341.60 | 1.33 | +2.36% | +1.23s (+0.05%) | `M8:DRILLING` |
| Z8 | 3 | 2343.90 ± 3.98 | 2341.60 / 2348.50 | 2.33 | +2.27% | -2.30s (-0.10%) | `M8:DRILLING;M3:TURNING` |
| Z8 | 4 | 2351.83 ± 6.38 | 2348.10 / 2359.19 | 3.67 | +1.93% | -7.93s (-0.34%) | 全部 4 项 |
| Z9 | 0 | 1509.40 ± 18.02 | 1498.50 / 1530.20 | 0.00 | — | — | `NONE` |
| Z9 | 1 | 1448.80 ± 0.35 | 1448.60 / 1449.20 | 1.00 | +4.01% | +60.60s (+4.01%) | `M8:DRILLING` |
| Z9 | 2 | 1448.60 ± 0.00 | 1448.60 / 1448.60 | 1.67 | +4.03% | +0.20s (+0.01%) | `M8:DRILLING` |
| Z9 | 3 | 1455.83 ± 6.31 | 1448.60 / 1460.20 | 2.33 | +3.55% | -7.23s (-0.50%) | `M8:DRILLING;M6:MILLING` |
| Z9 | 4 | 1453.13 ± 7.85 | 1448.60 / 1462.20 | 3.67 | +3.73% | +2.70s (+0.19%) | 全部 4 项 |

### 瓶颈根因诊断

在原 Z1—Z9 资格配置中，`DRILLING` 类别原始候选机器为 `[1, 2, 3, 5, 7, 8]`，但配置为 `currently_qualified=[1, 2, 3, 7]`、`recoverable=[8]`，导致 **`(M5, DRILLING)` 被永久封锁**。原始工艺数据中有 12 道大工时钻削工序的候选机器为 `(M5, M7)`，封锁 M5 后全部强制锁定在 M7 上，形成不可压缩的单机刚性下界（Z8 为 `2321.60 + 20.00 = 2341.60 s`，Z9 为 `1428.60 + 20.00 = 1448.60 s`），占比超过总工时的 97%。因此 $B=1$ 恢复 `M8:DRILLING` 后即触达下界，$B=2,3,4$ 无法继续降低最优 $C_{\max}$。

---

## 二、修正 `(M5, DRILLING)` 为可恢复后的探路对比（`m5_unblocked_pilot/`）

仅将 `(M5, DRILLING)` 加入 `recoverable["DRILLING"]`（总可恢复资格变为 5 项），使用 `ProcessKnowledgeGraph.from_recovery_instance(inst)` 重建知识图谱；`ALNS-Base` 与 `KG-ALNS` 代码、180 s 预算、初始解与参数完全不变（seed `101` 探路）：

| 实例 | $B$ | `ALNS-Base` ($C_{\max}$ / $N_{\text{rec}}$ / 恢复组合) | `KG-ALNS` ($C_{\max}$ / $N_{\text{rec}}$ / 恢复组合) | 相对 Base 改善 |
|---|---:|---|---|---:|
| Z8 | 0 | — | `2416.70 s` (0/0, 沿用 $B=0$ 结果) | — |
| Z8 | 1 | `2372.90 s` (1/1, `M3:TURNING`) | **`1498.00 s`** (1/1, `M5:DRILLING`) | **+874.90 s (+36.87%)** |
| Z8 | 2 | `1493.80 s` (2/2, `M5:DRILLING;M3:TURNING`) | `1493.80 s` (2/2, `M5:DRILLING;M3:TURNING`) | +0.00 s (+0.00%) |
| Z8 | 3 | `1493.80 s` (3/3, `M5:DRILLING;M6:MILLING;M3:TURNING`) | `1493.80 s` (**2/3**, `M5:DRILLING;M8:DRILLING`) | 同 $C_{\max}$，恢复数 -1 |
| Z8 | 4 | `1493.80 s` (4/4, `M5:DRILLING;M8:DRILLING;M6:MILLING;M3:TURNING`) | `1493.80 s` (**2/4**, `M5:DRILLING;M3:TURNING`) | 同 $C_{\max}$，恢复数 -2 |
| Z9 | 0 | — | `1530.20 s` (0/0, 沿用 $B=0$ 结果) | — |
| Z9 | 1 | `1448.60 s` (1/1, `M8:DRILLING`) | **`1074.19 s`** (1/1, `M5:DRILLING`) | **+374.41 s (+25.85%)** |
| Z9 | 2 | `1448.60 s` (2/2, `M8:DRILLING;M3:TURNING`) | **`929.46 s`** (2/2, `M5:DRILLING;M8:DRILLING`) | **+519.14 s (+35.84%)** |
| Z9 | 3 | `877.60 s` (3/3, `M5:DRILLING;M6:MILLING;M3:TURNING`) | **`861.40 s`** (3/3, `M5:DRILLING;M8:DRILLING;M3:TURNING`) | **+16.20 s (+1.85%)** |
| Z9 | 4 | `861.40 s` (4/4, `M5:DRILLING;M8:DRILLING;M6:MILLING;M3:TURNING`) | `861.40 s` (**3/4**, `M5:DRILLING;M8:DRILLING;M3:TURNING`) | 同 $C_{\max}$，恢复数 -1 |

---

## 核查说明与边界

1. **未改动算法源码**：所有运行均直接调用当前冻结分支上的 `j_rqs` 模块，未修改求解器、约束、目标或算子实现。
2. **验证完整性**：全部新增运行均通过 `validate_recovery_solution` 与 `recompute_recovery_metrics` 独立校验（满足 DAG、工件互斥、机器互斥、资格有效及 $N_{\text{rec}} \le B$）。
3. **当前探路局限**：`m5_unblocked_pilot/` 仅在 `Z8`、`Z9` 上以单种子 `seed=101` 运行，用于决定是否采纳修正后的资格配置及正式重跑所选 $B$ 值；正式论文使用前需补齐多种子与全实例运行。
