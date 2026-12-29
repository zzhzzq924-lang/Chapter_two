# 表C　典型工艺规则验证结果

| 编号 | 测试内容 | 知识关系 | 预期结果 | 实际结果 | 验证结果 |
| --- | --- | --- | --- | --- | --- |
| T01 | 叶片缺叶根特征 | JOB_HAS_FEATURE | FEATURE_COVERAGE | FEATURE_COVERAGE | 通过 |
| T02 | 普通钻削精度3，要求2 | REQUIREMENT_ALLOWS_METHOD | METHOD_NOT_APPLICABLE | METHOD_NOT_APPLICABLE | 通过 |
| T03a | 只选叶身方法B，未列前置成形 | METHOD_REQUIRES_METHOD | ["B0"] | ["B0"] | 通过 |
| T03b | 删除成品路线的前置成形工序 | METHOD_NEEDS_OPERATION | MISSING_PREREQUISITE_OR_UNRELATED_OPERATION | MISSING_PREREQUISITE_OR_UNRELATED_OPERATION | 通过 |
| T04 | 成形与精加工方向颠倒 | OPERATION_PRECEDES_OPERATION | MISSING_REQUIRED_ORDER | MISSING_REQUIRED_ORDER | 通过 |
| T05 | 保留原边并加入反向边 | OPERATION_PRECEDES_OPERATION | CYCLE | CYCLE | 通过 |
| T06 | 撤除全部铰加工能力及时间 | METHOD_HAS_MACHINE_TIME + Qualification(a,h) | ["rejected_by_resource", []] | ["rejected_by_resource", []] | 通过 |
| T07 | 铰资格永久无效 | METHOD_HAS_MACHINE_TIME + Qualification(a,h) | ["rejected_by_resource", []] | ["rejected_by_resource", []] | 通过 |
| T08 | 铰资格仅允许恢复 | METHOD_HAS_MACHINE_TIME + Qualification(a,h) | ["valid_routes", [2]] | ["valid_routes", [2]] | 通过 |
| T09 | 精铰候选包含有效、可恢复、禁用机器 | METHOD_HAS_MACHINE_TIME + Qualification(a,h) | ["valid_routes", [1, 2]] | ["valid_routes", [1, 2]] | 通过 |
| T10 | 孔、槽均依赖基面 | METHOD_PRECEDES_METHOD | [false, false, false, false] | [false, false, false, false] | 通过 |
| T11 | 磨孔前需半精镗与钻底孔 | METHOD_REQUIRES_METHOD | True | True | 通过 |
| T12 | 交换无序孔槽的列举次序 | OPERATION_PRECEDES_OPERATION | 1 | 1 | 通过 |
| T13 | 成形工序自环 | OPERATION_PRECEDES_OPERATION | INVALID_EDGE_OR_SELF_LOOP | INVALID_EDGE_OR_SELF_LOOP | 通过 |
| T14 | 先后边指向未定义工序 | OPERATION_PRECEDES_OPERATION | INVALID_EDGE_OR_SELF_LOOP | INVALID_EDGE_OR_SELF_LOOP | 通过 |
