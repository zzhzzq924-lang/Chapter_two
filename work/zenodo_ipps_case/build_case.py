"""Build and serialize the canonical RecoveryInstance for the Zenodo case."""

from __future__ import annotations

import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from j_rqs.phase5_generator import GeneratedPhase5Instance, Phase5GeneratorSpec, instance_hash, instance_to_dict, write_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import ProcessCategory, RecoveryCapabilityState, RecoveryInstance, RecoveryJob, RecoveryMachine, RecoveryOperation, RecoveryRoute


ROOT = Path(__file__).parent
DATA = ROOT / "data"
MILLISECONDS = Decimal("1000")


def ms(value: str) -> int:
    converted = (Decimal(value) * MILLISECONDS).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    if converted <= 0:
        raise ValueError(f"non-positive processing time: {value}")
    return int(converted)


def main() -> None:
    source = json.loads((DATA / "original_operations.json").read_text(encoding="utf-8"))
    selected = json.loads((DATA / "selected_routes.json").read_text(encoding="utf-8"))
    scenario = json.loads((DATA / "qualification_scenario.json").read_text(encoding="utf-8"))
    operations = {(int(job), row["operation_id"]): row for job, rows in source["jobs"].items() for row in rows}
    categories = tuple(ProcessCategory(item["category_id"], item["family"], item["feature_class"], item["description"]) for item in json.loads((DATA / "process_categories.json").read_text(encoding="utf-8")))
    machines = tuple(RecoveryMachine(item["machine_id"], f"M{item['machine_id']}", frozenset(item["basic_categories"])) for item in scenario["machines"])
    capability = RecoveryCapabilityState(
        currently_qualified={key: frozenset(value) for key, value in scenario["currently_qualified"].items()},
        recoverable={key: frozenset(value) for key, value in scenario["recoverable"].items()},
    )
    jobs = []
    for job_id in range(1, 6):
        routes = []
        for route in selected[str(job_id)]:
            ids = {operation_id: index for index, operation_id in enumerate(route["operations"], start=1)}
            route_ops = []
            for operation_id in route["operations"]:
                raw = operations[(job_id, operation_id)]
                machine_times = []
                for machine_id, entries in raw["machine_tool_times"].items():
                    chosen = min(entries, key=lambda item: Decimal(item["seconds"]))
                    machine_times.append((int(machine_id), ms(chosen["seconds"])))
                category = {"turning": "TURNING", "milling": "MILLING", "drilling": "DRILLING", "cutoff": "CUTOFF", "boring": "BORING", "reaming": "REAMING"}[raw["operation_type"]]
                route_ops.append(RecoveryOperation(ids[operation_id], category, tuple(machine_times), method_id=operation_id, feature_id=raw["feature_id"]))
            precedence = tuple(sorted((ids[a], ids[b]) for a, b in route["precedences"]))
            routes.append(RecoveryRoute(route["route_id"], tuple(route_ops), route["label"], precedence))
        jobs.append(RecoveryJob(job_id, tuple(routes)))
    instance = RecoveryInstance(
        "ZENODO_IPPS_5JOB_MACH8_B1",
        tuple(jobs), machines, categories, capability, 1,
        notes="Derived from Zenodo 10.5281/zenodo.15131252. Process and time facts are source-derived; qualification states and B=1 are simulated. Multi-tool vectors use the documented machine-major source-order rule and select the shortest legal tool per machine.",
        tags=("ZENODO", "IPPS", "SIMULATED_QUALIFICATIONS", "SOURCE_NETWORKS"),
    )
    spec = Phase5GeneratorSpec(instance.instance_id, 0, 5, 8, routes_per_job=4, features_per_job=(1, 1), recovery_limit=1, source="ZENODO_15131252_DERIVED", tags=instance.tags)
    bundle = GeneratedPhase5Instance(instance, spec, {"source_routes": {str(job.job_id): len(job.routes) for job in instance.jobs}, "time_unit": "0.001 seconds", "solver_experiment": False}, instance_hash(instance))
    write_instance(DATA / "case_instance.json", bundle)
    graph = ProcessKnowledgeGraph.from_recovery_instance(instance)
    graph.write_json(DATA / "knowledge_graph.json")
    issues = [
        "Multi-tool processing vectors are converted with machine-major order because the PDF lists machines before tools; this is a source-order conversion assumption and should be checked against the dataset authors if exact tool-level timing is required.",
        "The qualification state and B=1 are simulation extensions and are not Zenodo observations.",
    ]
    (ROOT / "reports" / "time_conversion_rules.md").write_text("# Time conversion rules\n\n- Internal unit: 0.001 seconds.\n- Decimal values are converted with exact Decimal arithmetic and half-up rounding.\n- For one-time-per-machine rows, the listed time maps directly to the listed machine.\n- For Cartesian machine/tool rows, the source-order rule is machine-major; the shortest listed tool time is retained for the canonical operation-machine matrix.\n", encoding="utf-8")
    (ROOT / "reports" / "conversion_issues.md").write_text("# Conversion issues\n\n" + "\n".join(f"- {item}" for item in issues) + "\n", encoding="utf-8")
    print(json.dumps({"instance_id": instance.instance_id, "instance_hash": bundle.instance_hash, "jobs": instance.num_jobs, "machines": instance.num_machines, "graph_nodes": len(graph.nodes), "graph_edges": len(graph.edges)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
