# KG-ALNS B2正式种子104/105配对验证

本报告基于PR #16冻结代码，对预先指定且未参与B2开发验证的M01–M08、seed104/105执行B1、B2和Random-ALNS配对运行，共16组、48次运行。B1/B2仅改变`diversity_control_enabled`；Random-ALNS沿用PR #10配置。

## 结果

| 实例/种子 | B1 | B2 | Random-ALNS | B1/B2 | B2/Random |
|---|---:|---:|---:|---|---|
| KG_MED_M01/104 | (46, 2) | (45, 3) | (44, 3) | RIGHT_WIN | RIGHT_WIN |
| KG_MED_M01/105 | (48, 2) | (48, 2) | (47, 3) | TIE | RIGHT_WIN |
| KG_MED_M02/104 | (35, 2) | (34, 3) | (34, 2) | RIGHT_WIN | RIGHT_WIN |
| KG_MED_M02/105 | (34, 2) | (34, 2) | (34, 2) | TIE | TIE |
| KG_MED_M03/104 | (53, 3) | (54, 3) | (55, 3) | LEFT_WIN | LEFT_WIN |
| KG_MED_M03/105 | (57, 3) | (53, 3) | (55, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M04/104 | (26, 1) | (26, 1) | (25, 1) | TIE | RIGHT_WIN |
| KG_MED_M04/105 | (25, 2) | (26, 2) | (25, 2) | LEFT_WIN | RIGHT_WIN |
| KG_MED_M05/104 | (59, 3) | (57, 3) | (58, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M05/105 | (59, 3) | (58, 3) | (61, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M06/104 | (52, 3) | (52, 3) | (58, 3) | TIE | LEFT_WIN |
| KG_MED_M06/105 | (57, 3) | (57, 3) | (52, 3) | TIE | RIGHT_WIN |
| KG_MED_M07/104 | (57, 3) | (50, 2) | (53, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M07/105 | (58, 3) | (52, 2) | (55, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M08/104 | (41, 3) | (35, 3) | (36, 3) | RIGHT_WIN | LEFT_WIN |
| KG_MED_M08/105 | (34, 3) | (33, 3) | (36, 3) | RIGHT_WIN | LEFT_WIN |

B1/B2胜平负：B1胜2、B2胜9、平5；B2/Random胜平负：B2胜9、Random胜6、平1。
B2的Best更新来源：知识直接搜索87次，随机回退19次。

## 证据边界

PR15/PR16的此前12组记录属于开发阶段/探索性验证；本报告的seed104/105是预先确定的未参与开发验证组。完整Trace只保存在本地work目录；本报告不覆盖历史实验。

代码基线：`605e39a1d8e16eddd05c302b46884e342953a091`；输入与输出SHA-256见`experiment_protocol.json`和`validation_report.json`。

