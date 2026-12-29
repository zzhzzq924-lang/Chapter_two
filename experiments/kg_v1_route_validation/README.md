# KG-V1 工艺知识图谱路线生成与合法性验证

[中文实验报告](KG_V1_工艺路线生成与合法性验证实验报告.md) · [验证记录](results/validation_report.json) · [叶片示例](results/figure_2_1.json)

本目录对应第二章 2.5.2。五个单件仿真实例仅输入特征需求、加工模板、规则、机器与资格。实验复用仓库的类型化图、工艺规则、路线语义签名和调度数据接口。无企业数据，不读 M 系列或 Zenodo 历史解。

## 复现

基于论文采用版 `73cd2c7d2a8fefa610226566d754728ce3a98354`。检出包含本目录的分支，在仓库根目录执行。实测 Windows、Python 3.12.10、OR-Tools 9.15.6755。新增模块只依赖标准库及已有项目模块，旧调度回归用到 OR-Tools。请勿用 Python 的 -O 模式，以免关闭接口断言。

```powershell
python -B -m unittest tests.test_kg_v1_routes tests.test_process_kg_route_reasoning -v
python -B -m experiments.kg_v1_route_validation.run --output work/kg_v1_reproduction_01
```

输出目录必须尚不存在。再次执行时换一个新目录。运行命令只做工艺规划和数据结构往返。原有回归套件包含微型求解测试。不要将其计入路线生成时间。已发布结果使用同一命令的 `--output experiments/kg_v1_route_validation/results`。单次计时随机器负载变化，平台、换行和计时差异会影响文件字节哈希。

## 入口与数据

- `cases.py` 定义原始仿真条件。A、H、U 依次表示初始有效、允许恢复和永久无效。未列出的机器类别不具备基本能力。工时单位为秒。方法的 requires 表示强制补入，before 只在两端同时存在时生效。
- `engine.py` 建图、匹配、组合、展开、检验、去重并注册合法路线。按特征和方法的二元键追踪工序。资格只表示静态事实。
- `reference.py` 从原始表独立穷举，用布尔矩阵求可达关系。每条参考记录依次保存特征与终选方法、工序及可用选项、先后传递闭包。机器选项为机器号、工时、a、h。
- `checks.py` 独立注入错误、边界条件及关系变化。`run.py` 生成数据和表格。测试位于 `tests/test_kg_v1_routes.py`。
- `results/inputs.json` 为输入快照。JSON 对象键均为字符串，程序原始定义中的机器号为整数。节点、关系见 `knowledge_graph_nodes.csv` 与 `knowledge_graph_edges.csv`，跨实例使用 instance_id 限定 ID。模式层行有 schema: 前缀。
- `candidate_trace.json` 与 `generated_routes.json` 分别提供完整候选和最终路线。对照 `reference_routes.json`、`recovery_instances.json` 和 `figure_2_1.json` 可复查集合、接口与展示编号。图示标签不等同于求解器工序下标。
- `instance_summary.csv`、`route_generation_results.csv`、`route_correctness_results.csv` 为正常组。`invalid_case_results.csv` 为独立异常及边界组。`relation_change_results.csv` 和 `relation_change_details.json` 为副本干预组，按终选方法组合匹配变更前后路线。
- 中文表格为 [表A](results/table_A.md)、[表B](results/table_B.md)、[表C](results/table_C.md)、[表D](results/table_D.md)，各有同名 UTF-8 BOM CSV。完整核验见 `validation_report.json`，原始输出字节校验见 `sha256.json`，不含清单自身。
