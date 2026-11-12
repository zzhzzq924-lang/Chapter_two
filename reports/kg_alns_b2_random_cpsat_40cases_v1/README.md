# KG-ALNS B2、Random-ALNS与CP-SAT完整40组对比

本报告覆盖8个中等规模实例、5个冻结种子和三种算法，共120条记录。历史记录只读复用；本批新增记录数为 **56**。

统一使用冻结初始解、180秒搜索/求解预算、ALNS局部修复2秒、workers=1及字典序目标。历史Trace未保存的检查点明确标记N/A，不进行插值。

本报告是描述性结果整理，不据此宣称统计显著性或算法优越性。

详见 `comparison_results.csv`、`paired_statistics.csv`、`convergence_checkpoints.csv` 与 `validation_report.json`。代码基线：`43e2c673abcd1eaf4878f115e751bc9224bc91a5`。
