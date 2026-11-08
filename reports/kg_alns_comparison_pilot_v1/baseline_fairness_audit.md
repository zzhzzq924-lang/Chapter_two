# 基线公平性审计

- 本预检使用四个固定状态：KG_MED_M01/101, KG_MED_M01/103, KG_MED_M08/101, KG_MED_M08/103。
- 冻结初始解生成阶段的 CP-SAT 上限为 20 秒；该成本已在历史阶段生成并单独记录，本轮不重复生成。
- 本轮每个新基线使用同一冻结初始解；CP-SAT 将其作为 hint，ALNS 直接将其作为 current/best 起点。
- 每个新运行的搜索/求解上限为60秒，CP-SAT workers=1，ALNS局部修复上限2秒。
- `Ordinary-ALNS` 是项目内部 `GENERAL_OPERATORS=(random, critical_path, bottleneck_machine)` 的简化基线，不是外部文献算法复现。
- `KG-ALNS-B1` 直接复用 phase8 B1-v3 已完成结果，不重复运行。
- phase6/phase7 的旧结果配置存在 legacy/informative 和六算子/七算子差异，因此不将其不加审计地替代当前四组对比结果。
- 所有算法共享实例路线空间、机器资格、恢复预算、工序先后、机器互斥和字典序目标。

基准代码：`0676a47bc1ff5ff6491154286a5e90cb7c131e97`。
