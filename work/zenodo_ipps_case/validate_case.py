"""Structural validation only; no scheduling solver is called."""

from __future__ import annotations

import json
from pathlib import Path

from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph


ROOT = Path(__file__).parent
DATA = ROOT / "data"


def main() -> None:
    bundle = load_instance(DATA / "case_instance.json")
    instance = bundle.instance
    checks = {
        "job_count": instance.num_jobs == 5,
        "machine_count": instance.num_machines == 8,
        "route_count_positive": all(job.routes for job in instance.jobs),
        "operation_machines_legal": True,
        "processing_times_positive_integer": True,
        "precedence_dag": True,
        "machine_basic_capability": True,
        "qualification_current_recoverable_disjoint": True,
        "recovery_limit_B1": instance.recovery_limit == 1,
        "roundtrip_hash_stable": instance_hash(instance) == bundle.instance_hash,
        "graph_roundtrip": False,
    }
    issues: list[str] = []
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                for machine_id, processing_time in operation.times:
                    if machine_id < 1 or machine_id > 8:
                        checks["operation_machines_legal"] = False
                    if processing_time <= 0 or not isinstance(processing_time, int):
                        checks["processing_times_positive_integer"] = False
                    if not instance.has_basic_capability(machine_id, operation.category_id):
                        checks["machine_basic_capability"] = False
            try:
                route.transitive_precedences()
            except ValueError as error:
                checks["precedence_dag"] = False
                issues.append(str(error))
    for category in instance.categories:
        current = instance.capability.currently_qualified_machines(category.category_id)
        recoverable = instance.capability.recoverable_machines(category.category_id)
        if current & recoverable:
            checks["qualification_current_recoverable_disjoint"] = False
            issues.append(f"qualification overlap: {category.category_id}")
    graph = ProcessKnowledgeGraph.load_json(DATA / "knowledge_graph.json")
    checks["graph_roundtrip"] = graph.metadata.get("instance_id") == instance.instance_id
    result = {"status": "PASS" if all(checks.values()) and not issues else "FAIL", "solver_called": False, "checks": checks, "issues": issues, "instance_hash": bundle.instance_hash, "graph_metadata": graph.metadata}
    (ROOT / "reports" / "instance_validation.md").write_text("# Instance structural validation\n\n" + json.dumps(result, indent=2, ensure_ascii=False) + "\n\nThis is a structure-only validation. No scheduling feasibility or optimization solve was run.\n", encoding="utf-8")
    (ROOT / "reports" / "instance_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
