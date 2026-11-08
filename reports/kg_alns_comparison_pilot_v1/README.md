# KG-ALNS正式对比实验：四组小规模预检

## 实验目的

比较 CP-SAT、项目内部 Ordinary-ALNS、Random-ALNS 与已验证 B1 版本七算子 KG-ALNS。本文轮只做四组预检，不开展消融、Top3 或 B2 实验。

## 时间与公平性

冻结初始解生成阶段使用过20秒 CP-SAT；该成本不被伪装为60秒搜索，报告中单独列出。四种方法均从同一冻结初始解出发；CP-SAT使用该解作为hint，ALNS直接使用该解作为起点。新运行求解/搜索上限60秒，workers=1。

## 结果文件

`comparison_results.csv` 每行对应一个算法/实例/种子运行；`summary.json` 保存逐组配对与按算法汇总；`baseline_fairness_audit.md` 记录配置和口径审计。

代码基线：`0676a47bc1ff5ff6491154286a5e90cb7c131e97`。

## 当前验证状态

共记录 16 条结果，其中新增运行 12 条、复用 B1-v3 4 条；独立验证：通过。

Ordinary-ALNS 仅表示本项目内部三类通用邻域算子基线，不声称为外部文献复现。
