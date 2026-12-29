"""Run KG-V1 once in a fresh directory. Python -m entry point."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

from .cases import cases
from .checks import tests, interventions
from .engine import generate, convert
from .reference import enumerate_reference, compare


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cell(value):
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: cell(v) for k, v in row.items()} for row in rows)


def table(path, title, labels, values):
    rows = [dict(zip(labels.split(), row, strict=True)) for row in values]
    write_csv(path.with_suffix(".csv"), rows)

    def line(items):
        return "| " + " | ".join(str(cell(v)).replace("|", "&#124;") for v in items) + " |"

    body = [f"# {title}", "", line(rows[0]), line(["---"] * len(rows[0]))]
    body.extend(line(row.values()) for row in rows)
    path.with_suffix(".md").write_text("\n".join(body) + "\n", encoding="utf-8")


def paper(out, stats, counts, checks, anomalies, changes):
    def verdict(passed):
        return "通过" if passed else "未通过"

    table(out/"table_A", "表A　工艺知识验证实例基本信息",
          "实例编号 加工特征数 加工方法数 工序模板数 机器数 知识实体数 语义关系数",
          [[v["instance_id"], v["number_of_features"], v["number_of_methods"],
            v["number_of_operations"], v["number_of_machines"], v["number_of_nodes"],
            v["number_of_edges"]] for v in stats])
    table(out/"table_B", "表B　候选工艺路线生成与合法性检验结果",
          "实例编号 初始候选路线数 去重后候选数 需求不满足 规则不满足 先后关系不满足 资源不满足 最终合法路线数 独立参考路线数 集合一致性",
          [[v["instance_id"], v["generated_candidates"], v["unique_candidates"],
            v["rejected_by_cover"], v["rejected_by_rule"], v["rejected_by_dag"],
            v["rejected_by_resource"], v["valid_routes"], c["reference_valid_routes"],
            "一致" if c["exact_set_match"] else "不一致"] for v, c in zip(counts, checks, strict=True)])
    table(out/"table_C", "表C　典型工艺规则验证结果",
          "编号 测试内容 知识关系 预期结果 实际结果 验证结果",
          [[t["test_id"], t["condition"], t["relation"], t["expected"], t["actual"],
            verdict(t["passed"])] for t in anomalies])
    table(out/"table_D", "表D　语义关系变化对候选路线生成结果的影响",
          "编号 关系变化类型 变化前合法路线数 变化后合法路线数 受影响工序模板 变化原因 是否符合预期",
          [[v["id"], v["change"], v["count_before"], v["count_after"], v["affected"],
            v["reason"], verdict(v["passed"])] for v in changes])


def run(out):
    if not __debug__:
        raise RuntimeError("Do not disable interface assertions")
    out.mkdir(parents=True, exist_ok=False)
    inputs = cases()
    stats, counts, checks, nodes, edges = [], [], [], [], []
    routes, refs, traces, mappings, mismatch = {}, {}, {}, {}, {}
    for name, data in inputs.items():
        reference = enumerate_reference(data)
        result = generate(data)
        g = result["graph"].to_dict()
        # Instance-local IDs are qualified by the instance_id column.
        nodes.extend(dict(instance_id=name, **row) for row in g["nodes"])
        edges.extend(dict(instance_id=name, **row) for row in g["edges"])
        entities = Counter(n["node_type"] for n in g["nodes"]
                           if not n["node_id"].startswith("schema:"))
        states = Counter(n["attributes"]["state"] for n in g["nodes"]
                         if n["node_type"] == "Qualification")
        stats.append(dict(instance_id=name, number_of_features=entities["Feature"],
                          number_of_methods=entities["Method"], number_of_operations=len(data["methods"]),
                          number_of_machines=entities["Machine"], number_of_categories=entities["ProcessCategory"],
                          number_of_qualifications=entities["Qualification"], number_of_nodes=sum(entities.values()),
                          number_of_edges=sum(not e["subject_id"].startswith("schema:") for e in g["edges"]),
                          operation_occurrences=entities["Operation"], current=states["CURRENT"],
                          recoverable=states["RECOVERABLE"], unavailable=states["UNAVAILABLE"],
                          with_schema_nodes=len(g["nodes"]), with_schema_edges=len(g["edges"])))
        counts.append(dict(instance_id=name, **result["metrics"]))
        kg = set(result["accepted"])
        checks.append(dict(instance_id=name, **compare(kg, reference)))
        if kg != reference:
            mismatch[name] = dict(unexpected=sorted(kg-reference), missing=sorted(reference-kg))
        routes[name], traces[name] = result["routes"], result["trace"]
        refs[name] = sorted(reference)
        mappings[name] = convert(name, result) if kg else None
        m = result["metrics"]
        assert m["generated_candidates"] == m["removed_duplicates"] + m["unique_candidates"]
        assert m["unique_candidates"] == len(kg) + sum(v for k, v in m.items() if k.startswith("rejected_by"))
    anomalies = tests(inputs)
    changes, details = interventions(inputs)
    for file, rows in [("instance_summary", stats), ("route_generation_results", counts),
                       ("route_correctness_results", checks), ("invalid_case_results", anomalies),
                       ("relation_change_results", changes), ("knowledge_graph_nodes", nodes),
                       ("knowledge_graph_edges", edges)]:
        write_csv(out/(file + ".csv"), rows)
    example = dict(inputs=inputs["KG02"], reasoning=traces["KG02"], legal=routes["KG02"],
                   rejected=[v for v in traces["KG02"]["candidates"] if v["result"].startswith("rejected")],
                   model_ids=mappings["KG02"]["mapping"])
    for file, obj in [("inputs", inputs), ("generated_routes", routes), ("candidate_trace", traces),
                      ("reference_routes", refs), ("recovery_instances", mappings),
                      ("relation_change_details", details), ("figure_2_1", example)]:
        dump(out/(file + ".json"), obj)
    paper(out, stats, counts, checks, anomalies, changes)
    failures = [r for r in anomalies + changes if not r["passed"]]
    mapped = {k: len(v["mapping"]) if v else 0 for k, v in mappings.items()}
    passed = not mismatch and not failures and all(mapped.values())
    validation = dict(base="73cd2c7d2a8fefa610226566d754728ce3a98354", python=platform.python_version(),
                      platform=platform.system(), constructed=True, exact_comparison=checks,
                      mismatch=mismatch, tests_passed=sum(t["passed"] for t in anomalies),
                      tests_total=len(anomalies), interventions_passed=sum(t["passed"] for t in changes),
                      interventions_total=len(changes), failures=failures, converted=mapped,
                      schedule_feasibility_checked=False, passed=passed)
    dump(out/"validation_report.json", validation)
    dump(out/"sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(out.iterdir())})
    print("KG-V1", "PASS" if passed else "FAIL", mapped, out)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(0 if run(parser.parse_args().output) else 1)
