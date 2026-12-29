"""Counterexamples and interventions on isolated copies of the input facts."""
from copy import deepcopy
from dataclasses import replace
from .engine import generate, validate, expand, signature
from .reference import enumerate_reference
from j_rqs.route_reasoning import deduplicate_candidates


def tests(inputs):
    rows = []

    def record(code, condition, expected, actual, relation, rule, reason):
        rows.append(dict(test_id=code, condition=condition, expected=expected, actual=actual,
                         passed=actual == expected, relation=relation, rule=rule, reason=reason))

    blade = generate(inputs["KG02"])
    g = blade["graph"]
    choice, b = next((c, r) for c, r in blade["accepted"].values() if c["F12"] == "B")
    pre = ("F12", "B0")
    finish = ("F12", "B")

    def without(r, k):
        return replace(r, operations=tuple(o for o in r.operations if o.key != k),
                       precedences=tuple(edge for edge in r.precedences if k not in edge))

    def reject(code, note, graph, methods, candidate, constraint, token, edge):
        problems = validate(graph, methods, candidate)
        actual = next((x.split(":")[0] for x in problems[constraint] if x.split(":")[0] == token),
                      "未检出")
        record(code, note, token, actual, edge, constraint, str(problems[constraint]))

    reject("T01", "叶片缺叶根特征", g, {f: m for f, m in choice.items() if f != "F13"},
           without(b, ("F13", "R")), "cover", "FEATURE_COVERAGE", "JOB_HAS_FEATURE")
    hole = generate(inputs["KG01"])["graph"]
    invalid, _, _ = expand(hole, 1, {"F11": "L"})
    reject("T02", "普通钻削精度3，要求2", hole, {"F11": "L"}, invalid,
           "rule", "METHOD_NOT_APPLICABLE", "REQUIREMENT_ALLOWS_METHOD")
    added = next(x["prerequisites"] for x in blade["trace"]["candidates"] if x["choice"] == choice)
    record("T03a", "只选叶身方法B，未列前置成形", ["B0"], [x["added"] for x in added],
           "METHOD_REQUIRES_METHOD", "补充", "追溯直接前置模板")
    reject("T03b", "删除成品路线的前置成形工序", g, choice, without(b, pre), "rule",
           "MISSING_PREREQUISITE_OR_UNRELATED_OPERATION", "METHOD_NEEDS_OPERATION")
    reverse = tuple((v, u) if (u, v) == (pre, finish) else (u, v) for u, v in b.precedences)
    reject("T04", "成形与精加工方向颠倒", g, choice, replace(b, precedences=reverse),
           "rule", "MISSING_REQUIRED_ORDER", "OPERATION_PRECEDES_OPERATION")
    reject("T05", "保留原边并加入反向边", g, choice,
           replace(b, precedences=b.precedences + ((finish, pre),)),
           "dag", "CYCLE", "OPERATION_PRECEDES_OPERATION")

    for code, note in [("T06", "撤除全部铰加工能力及时间"), ("T07", "铰资格永久无效"),
                       ("T08", "铰资格仅允许恢复"), ("T09", "精铰候选包含有效、可恢复、禁用机器")]:
        d = deepcopy(inputs["KG01"])
        if code == "T06":
            del d["machines"][2]["铰"]
            d["methods"]["R"]["times"].clear()
        if code == "T07":
            d["machines"][2]["铰"] = "U"
        if code == "T09":
            d["machines"][1]["铰"] = "A"
            d["machines"][3] = {"铰": "U"}
            d["methods"]["R"]["times"].update({1: 12, 3: 6})
        result = generate(d)
        c = next(x for x in result["trace"]["candidates"] if x["choice"]["F11"] == "R")
        opts = c["resources"][0]["candidates"]
        actual = [c["result"], [x["machine_id"] for x in opts if x["usable"]]]
        expected = (["rejected_by_resource", []] if code in ("T06", "T07")
                    else ["valid_routes", [1, 2] if code == "T09" else [2]])
        record(code, note, expected, actual, "METHOD_HAS_MACHINE_TIME + Qualification(a,h)",
               "Resource", str([(o["machine_id"], o["status"]) for o in opts]) if opts else "无加工边")

    plate = generate(inputs["KG03"])
    pairs = [any({u[0], v[0]} == {"F12", "F13"} for u, v in r.precedence_closure())
             for _, r in plate["accepted"].values()]
    record("T10", "孔、槽均依赖基面", [False] * 4, pairs, "METHOD_PRECEDES_METHOD",
           "偏序", "逐条检查孔、槽间有无可达关系")
    complex_case = generate(inputs["KG05"])
    multi = [r for c, r in complex_case["accepted"].values() if c["F12"] == "G"]
    needed = {(("F12", "B0"), ("F12", "B1")), (("F12", "B1"), ("F12", "G"))}
    record("T11", "磨孔前需半精镗与钻底孔", True,
           bool(multi) and all(needed <= set(r.precedences) for r in multi),
           "METHOD_REQUIRES_METHOD", "多层闭包", "检查两条直接边及端点")
    c, r = next(iter(plate["accepted"].values()))
    other = replace(r, operations=(r.operations[0], r.operations[2], r.operations[1]))
    record("T12", "交换无序孔槽的列举次序", 1,
           len({signature(c, v) for v in (r, other)}), "OPERATION_PRECEDES_OPERATION",
           "语义去重", f"原有去重函数也保留{len(deduplicate_candidates([r, other]))}条")
    for code, target, token in [("T13", pre, "INVALID_EDGE_OR_SELF_LOOP"),
                                ("T14", ("F12", "absent"), "INVALID_EDGE_OR_SELF_LOOP")]:
        reject(code, "成形工序自环" if code == "T13" else "先后边指向未定义工序", g, choice,
               replace(b, precedences=b.precedences + ((pre, target),)), "dag", token,
               "OPERATION_PRECEDES_OPERATION")
    return rows


def interventions(inputs):
    baseline = generate(inputs["KG02"])

    def by_method(result):
        return {sig[0]: sig for sig in result["accepted"]}

    old = by_method(baseline)
    rows, detail = [], {}
    changes = [
        ("R1", "删除特征适用关系", "F12→B", "删除", "B", "B0、B", "删除", "叶身不再允许方法B"),
        ("R2", "增加必要前置", "B0无前置方法", "B0需A0", "B", "A0、B0", "变更", "成形前增加粗加工"),
        ("R3", "取消恢复许可", "M3/r5 H", "M3/r5 U", "B", "B0", "删除", "唯一候选机器资格不可用"),
        ("R4", "删除候选机器", "A可用M2、M3", "A仅可用M2", "A", "A", "变更", "仍有M2可执行"),
        ("R5", "增加先后关系", "B0→B", "再加B→B0", "B", "B0、B", "删除", "两工序相互等待"),
    ]
    for code, kind, before, after, method, ops, effect, reason in changes:
        d = deepcopy(inputs["KG02"])
        if code == "R1":
            d["features"]["F12"]["choices"].remove("B")
        elif code == "R2":
            d["methods"]["B0"]["requires"].append("A0")
        elif code == "R3":
            d["machines"][3]["r5"] = "U"
        elif code == "R4":
            del d["methods"]["A"]["times"][3]
        else:
            d["before"].append(("B", "B0"))
        result = generate(d)
        new = by_method(result)
        target = {k for k in old if dict(k)["F12"] == method}
        changed = {k for k in old.keys() & new.keys() if old[k] != new[k]}
        removed = old.keys() - new.keys()
        ok = (bool(target) and not (new.keys() - old.keys())
              and (removed == target and not changed if effect == "删除"
                   else changed == target and not removed))
        if code == "R2":
            ok &= all((("F12", "A0"), ("F12", "B0")) in new[k][2] for k in target & new.keys())
        if code == "R4":
            ok &= all([v[0] for v in op[3]] == [2] for k in changed for op in new[k][1] if op[1] == "A")
        rows.append(dict(id=code, change=kind, before=before, after=after, expected=effect+method,
                         count_before=len(old), count_after=len(new), affected=ops, reason=reason,
                         dropped=sorted(removed), modified=sorted(changed), added=sorted(new.keys()-old.keys()),
                         passed=bool(ok and set(new.values()) == enumerate_reference(d))))
        detail[code] = dict(before=baseline["routes"], after=result["routes"],
                            removed_signatures=sorted(set(old.values()) - set(new.values())),
                            added_signatures=sorted(set(new.values()) - set(old.values())),
                            trace=result["trace"])
    return rows, detail
