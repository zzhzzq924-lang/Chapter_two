"""Generate phase-five-A paired instances and run small exact checks."""

from __future__ import annotations

import json
import csv
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]

from j_rqs.benchmark_adapters import (
    adapt_peng_operation_table,
    discover_local_benchmarks,
    load_peng_public_dataset,
    parse_standard_fjsp_text,
)
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.paired_instance_generator import (
    build_master_from_instance,
    build_master_from_phase5,
    build_nested_flexibility_levels,
    create_paired_variants,
    create_route_qualification_synergy_master,
    duplicate_with_budget,
    instance_is_subset,
    preconfigure_qualifications,
    validate_paired_variants,
    write_master,
    write_variant,
)
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.phase5_generator import (
    Phase5GeneratorSpec,
    generate_phase5_instance,
    instance_hash,
    instance_to_dict,
)
from j_rqs.process_examples import synthetic_process_rules
from j_rqs.process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    ProcessKnowledgeGraph,
)
from j_rqs.qualification_sharing_metrics import (
    compare_sharing_metrics,
    compute_sharing_metrics,
    create_shared_vs_split_qualification_pair,
)
from j_rqs.recovery_solver import (
    RecoverySolveOutcome,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution
from j_rqs.route_reasoning import (
    build_recovery_instance_from_candidates,
    generate_candidate_routes,
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def write_inventory_csv(path: Path, inventory) -> None:
    fields = [
        "benchmark_id",
        "path",
        "source_type",
        "original_source",
        "version_or_instance",
        "sha256",
        "operation_machine_times",
        "legal_alternative_routes",
        "current_qualifications",
        "recoverable_qualifications",
        "cross_job_shared_qualifications",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in inventory.entries:
            writer.writerow({
                field: getattr(entry, field)
                for field in fields
                if hasattr(entry, field)
            })


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            if existing.get("case_id") == payload.get("case_id"):
                if existing.get("instance_id") != payload.get("instance_id"):
                    raise RuntimeError(
                        f"case_id collision: {payload.get('case_id')}"
                    )
                return
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(payload, sort_keys=True, ensure_ascii=False)
        )
        handle.write("\n")
        handle.flush()


def write_instance_record(
    path: Path,
    instance,
    *,
    master_id: str,
    source_type: str,
    extension_notes: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    write_json(
        path,
        {
            "instance_id": instance.instance_id,
            "instance_hash": instance_hash(instance),
            "master_id": master_id,
            "source_type": source_type,
            "extension_notes": extension_notes,
            "metadata": metadata or {},
            "instance": instance_to_dict(instance),
        },
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def solve_record(
    case_id: str,
    instance,
    *,
    category: str,
    time_limit_s: float = 10.0,
) -> dict[str, Any]:
    outcome: RecoverySolveOutcome = solve_recovery_instance(
        instance,
        RecoverySolverConfig(
            time_limit_s=time_limit_s,
            workers=1,
            random_seed=0,
        ),
    )
    issues = (
        validate_recovery_solution(instance, outcome.solution)
        if outcome.solution is not None else ()
    )
    return {
        "case_id": case_id,
        "category": category,
        "instance_id": instance.instance_id,
        "recovery_limit": instance.recovery_limit,
        "source_tags": list(instance.tags),
        "status": outcome.status,
        "makespan": outcome.makespan,
        "recovery_count": outcome.recovery_count,
        "makespan_optimal": outcome.makespan_optimal,
        "recovery_count_optimal": outcome.recovery_count_optimal,
        "makespan_bound": outcome.makespan_bound,
        "recovery_count_bound": outcome.recovery_count_bound,
        "wall_time_s": outcome.wall_time_s,
        "validation_ok": not issues,
        "validation_issues": [
            f"{issue.code}: {issue.detail}" for issue in issues
        ],
        "solution": (
            solution_to_dict(outcome.solution)
            if outcome.solution is not None else None
        ),
    }


def main() -> None:
    inventory = discover_local_benchmarks(ROOT)
    write_json(HERE / "benchmark_inventory.json", inventory.to_dict())
    write_inventory_csv(HERE / "benchmark_inventory.csv", inventory)

    bundle = generate_phase5_instance(
        Phase5GeneratorSpec(
            instance_id="PHASE5A_PAIRED_MASTER",
            seed=5101,
            num_jobs=3,
            num_machines=6,
            routes_per_job=3,
            features_per_job=(2, 2),
            sharing_strength=0.8,
            current_qualification_ratio=0.7,
            recovery_qualification_ratio=0.6,
            recovery_limit=2,
            precedence_complexity=0.4,
            base_time_range=(2, 6),
            tags=("PHASE5A", "MASTER"),
        )
    )
    master = build_master_from_phase5(
        bundle,
        extension_notes=(
            "All paired variants are controlled subsets of this frozen "
            "synthetic generic-machining master."
        ),
    )
    write_master(HERE / "master" / "master.json", master)

    paired = create_paired_variants(master)
    pair_validation = validate_paired_variants(master, paired)
    for key, variant in paired.items():
        write_variant(HERE / "paired" / f"{key}.json", variant)
        append_jsonl(
            HERE / "solver_results.jsonl",
            solve_record(
                f"PAIRED_{key}",
                variant.instance,
                category="PAIRED_A_D",
            ),
        )

    scaled_pair_summary = {}
    for num_jobs in (5, 8, 12):
        masters = {
            "SYNERGY": create_route_qualification_synergy_master(
                num_jobs,
                instance_id=f"PHASE5B_SYNERGY_J{num_jobs}",
                seed=6000 + num_jobs,
            ),
        }
        random_bundle = generate_phase5_instance(
            Phase5GeneratorSpec(
                instance_id=f"PHASE5B_RANDOM_J{num_jobs}",
                seed=7000 + num_jobs,
                num_jobs=num_jobs,
                num_machines=min(16, max(8, num_jobs + 2)),
                routes_per_job=3,
                features_per_job=(2, 3),
                sharing_strength=0.65,
                current_qualification_ratio=0.65,
                recovery_qualification_ratio=0.55,
                recovery_limit=max(2, num_jobs // 4),
                precedence_complexity=0.45,
                base_time_range=(4, 12),
                tags=("PHASE5B", "UNFILTERED_RANDOM"),
            )
        )
        masters["RANDOM"] = build_master_from_phase5(
            random_bundle,
            source_type="SYNTHETIC_PHASE5B_UNFILTERED",
            original_source="phase-five unified generator with fixed seed",
            extension_notes=(
                "Generated before seeing A-D outcomes; not selected by synergy."
            ),
        )
        for family, scaled_master in masters.items():
            scaled_variants = create_paired_variants(scaled_master)
            write_master(
                HERE / "scaled"
                / f"J{num_jobs}_{family}_MASTER.json",
                scaled_master,
            )
            records = {}
            time_limit = 5.0 if num_jobs == 5 else (3.0 if num_jobs == 8 else 2.0)
            for key, variant in scaled_variants.items():
                case_id = f"PAIR_SCALE_J{num_jobs}_{family}_{key}"
                write_variant(
                    HERE / "scaled" / f"J{num_jobs}_{family}_{key}.json",
                    variant,
                )
                record = solve_record(
                    case_id,
                    variant.instance,
                    category="PAIRED_SCALED",
                    time_limit_s=time_limit,
                )
                append_jsonl(HERE / "solver_results.jsonl", record)
                records[key] = record
            cmax = {
                key: record["makespan"] for key, record in records.items()
            }
            all_optimal = all(
                record["status"] == "OPTIMAL"
                for record in records.values()
            )
            synergy = None
            if all(record["makespan"] is not None for record in records.values()):
                synergy = (
                    int(cmax["B"]) + int(cmax["C"])
                    - int(cmax["A"]) - int(cmax["D"])
                )
            scaled_pair_summary[f"J{num_jobs}_{family}"] = {
                "num_jobs": num_jobs,
                "family": family,
                "master_hash": scaled_master.instance_hash,
                "cmax": cmax,
                "recovery_counts": {
                    key: record["recovery_count"]
                    for key, record in records.items()
                },
                "statuses": {
                    key: record["status"] for key, record in records.items()
                },
                "synergy": synergy,
                "synergy_is_exact": all_optimal,
                "classification": (
                    "EXACT_OPTIMAL_SYNERGY"
                    if all_optimal else "LIMITED_TIME_OBSERVATION"
                ),
            }
    write_json(
        HERE / "scaled" / "scaled_pair_summary.json",
        scaled_pair_summary,
    )

    nested = build_nested_flexibility_levels(master)
    nested_membership = {
        "low_subset_medium": instance_is_subset(
            nested[0].instance, nested[1].instance
        ),
        "medium_subset_high": instance_is_subset(
            nested[1].instance, nested[2].instance
        ),
    }
    for variant in nested:
        write_variant(
            HERE / "nested" / f"{variant.variant_id}.json", variant
        )
        append_jsonl(
            HERE / "solver_results.jsonl",
            solve_record(
                f"NESTED_{variant.variant_id}",
                variant.instance,
                category="NESTED_FLEXIBILITY",
            ),
        )

    budgets = (0, 1, 2, 3, 4)
    budget_instances = {
        budget: duplicate_with_budget(
            master, budget, suffix=f"BUDGET_{budget}"
        )
        for budget in budgets
    }
    for budget, instance in budget_instances.items():
        write_instance_record(
            HERE / "budget" / f"B{budget}.json",
            instance,
            master_id=master.master_id,
            source_type=master.source_type,
            extension_notes=(
                "Only recovery_limit changes from the frozen master."
            ),
            metadata={"budget": budget},
        )
        append_jsonl(
            HERE / "solver_results.jsonl",
            solve_record(
                f"BUDGET_{budget}",
                instance,
                category="BUDGET",
            ),
        )

    joint_protocol = RecoverySolverConfig(
        time_limit_s=10.0, workers=1, random_seed=0
    )
    joint_b2 = solve_recovery_instance(
        budget_instances[2], joint_protocol
    )
    preconfigured_b2, selected_b2 = preconfigure_qualifications(
        budget_instances[2],
        budget=2,
        instance_id="PHASE5A_PRECONFIGURED_B2",
    )
    write_json(
        HERE / "budget" / "preconfigured_B2.json",
        {
            "selected_pairs": [list(pair) for pair in selected_b2],
            "rule": "coverage_1000 + operations_10 + speed_saving",
        },
    )
    write_instance_record(
        HERE / "budget" / "preconfigured_B2_instance.json",
        preconfigured_b2,
        master_id=master.master_id,
        source_type="PRECONFIGURED_QUALIFICATION_STRATEGY",
        extension_notes=(
            "Selected qualifications are marked current before scheduling; "
            "the joint model can choose its own portfolio."
        ),
        metadata={"selected_pairs": [list(pair) for pair in selected_b2]},
    )
    preconfigured_outcome = solve_recovery_instance(
        preconfigured_b2, joint_protocol
    )
    strategy_records = []
    for name, instance, outcome in (
        ("JOINT_B2", budget_instances[2], joint_b2),
        ("PRECONFIGURED_B2", preconfigured_b2, preconfigured_outcome),
    ):
        strategy_records.append({
            "strategy": name,
            "instance_id": instance.instance_id,
            "status": outcome.status,
            "makespan": outcome.makespan,
            "recovery_count": outcome.recovery_count,
            "selected_prequalification_count": (
                len(selected_b2) if name.startswith("PRECONFIGURED") else None
            ),
            "wall_time_s": outcome.wall_time_s,
            "validation_ok": (
                outcome.solution is not None
                and not validate_recovery_solution(
                    instance, outcome.solution
                )
            ),
        })
    write_json(
        HERE / "budget" / "preconfigured_vs_joint.json",
        strategy_records,
    )

    sharing_instances = create_shared_vs_split_qualification_pair(
        num_jobs=3, recovery_limit=1
    )
    sharing_records = {}
    sharing_outcomes = {}
    for structure, instance in sharing_instances.items():
        write_json(
            HERE / "sharing" / f"{structure}.json",
            {
                "structure": structure,
                "note": (
                    "controlled qualification-administration counterfactual; "
                    "physical tasks, machines and times are identical"
                ),
                "instance_id": instance.instance_id,
                "instance_hash": instance_hash(instance),
                "recovery_limit": instance.recovery_limit,
                "categories": [
                    category.category_id for category in instance.categories
                ],
                "instance": instance_to_dict(instance),
                "operations": [
                    {
                        "job_id": job.job_id,
                        "category_id": job.routes[0].operations[0].category_id,
                        "times": list(job.routes[0].operations[0].times),
                    }
                    for job in instance.jobs
                ],
            },
        )
        outcome = solve_recovery_instance(
            instance, joint_protocol
        )
        sharing_outcomes[structure] = outcome
        metrics = compute_sharing_metrics(instance, outcome.solution)
        sharing_records[structure] = {
            "status": outcome.status,
            "makespan": outcome.makespan,
            "recovery_count": outcome.recovery_count,
            "metrics": metrics.to_dict(),
            "validation_ok": not validate_recovery_solution(
                instance, outcome.solution
            ),
        }
    sharing_records["comparison"] = compare_sharing_metrics({
        key: compute_sharing_metrics(
            sharing_instances[key], sharing_outcomes[key].solution
        )
        for key in ("shared", "split")
    })
    write_json(HERE / "sharing" / "sharing_results.json", sharing_records)

    effective_budget_master = build_master_from_instance(
        sharing_instances["split"],
        source_type="CONTROLLED_SYNTHETIC_BUDGET_MASTER",
        original_source="shared-vs-split qualification counterfactual",
        extension_notes=(
            "Three independent qualification categories with identical "
            "physical tasks, machines, and processing times."
        ),
    )
    effective_budget_instances = {
        budget: duplicate_with_budget(
            effective_budget_master,
            budget,
            suffix=f"EFFECTIVE_B{budget}",
        )
        for budget in (0, 1, 2, 3)
    }
    effective_budget_records = []
    for budget, instance in effective_budget_instances.items():
        write_instance_record(
            HERE / "budget_effective" / f"B{budget}.json",
            instance,
            master_id=effective_budget_master.master_id,
            source_type="CONTROLLED_SYNTHETIC_BUDGET_MASTER",
            extension_notes=(
                "Same physical tasks and qualification domain; only B changes."
            ),
            metadata={"budget": budget},
        )
        record = solve_record(
            f"BUDGET_EFFECT_{budget}",
            instance,
            category="BUDGET_EFFECT",
        )
        append_jsonl(HERE / "solver_results.jsonl", record)
        effective_budget_records.append(record)
    write_json(
        HERE / "budget" / "effective_budget_results.json",
        effective_budget_records,
    )

    effective_preconfigured, effective_selected = preconfigure_qualifications(
        effective_budget_instances[2],
        budget=2,
        instance_id="PHASE5A_EFFECTIVE_PRECONFIGURED_B2",
    )
    effective_joint_outcome = solve_recovery_instance(
        effective_budget_instances[2], joint_protocol
    )
    effective_preconfigured_outcome = solve_recovery_instance(
        effective_preconfigured, joint_protocol
    )
    write_json(
        HERE / "budget" / "effective_preconfigured_vs_joint.json",
        {
            "selected_prequalifications": [
                list(pair) for pair in effective_selected
            ],
            "joint": {
                "status": effective_joint_outcome.status,
                "makespan": effective_joint_outcome.makespan,
                "recovery_count": effective_joint_outcome.recovery_count,
            },
            "preconfigured": {
                "status": effective_preconfigured_outcome.status,
                "makespan": effective_preconfigured_outcome.makespan,
                "prequalification_count": len(effective_selected),
            },
        },
    )
    write_instance_record(
        HERE / "budget_effective" / "preconfigured_B2.json",
        effective_preconfigured,
        master_id=effective_budget_master.master_id,
        source_type="PRECONFIGURED_QUALIFICATION_STRATEGY",
        extension_notes="Deterministic coverage-first prequalification at B=2.",
        metadata={
            "selected_pairs": [list(pair) for pair in effective_selected]
        },
    )

    rules = synthetic_process_rules()
    jobs = (
        JobDemand(
            1,
            (
                FeatureDemand("datum", "DATUM", 3),
                FeatureDemand("slot", "SLOT", 2, 2, "STEEL"),
            ),
        ),
        JobDemand(
            2,
            (FeatureDemand("rot", "ROT", 2, 2, "STEEL"),),
        ),
    )
    graph = ProcessKnowledgeGraph.build(rules, jobs)
    generated_routes = {
        job.job_id: generate_candidate_routes(graph, rules, job)
        for job in jobs
    }
    kg_instance = build_recovery_instance_from_candidates(
        rules,
        generated_routes,
        recovery_limit=1,
        instance_id="PHASE5A_KG_GENERATED",
    )
    kg_master = build_master_from_instance(
        kg_instance,
        source_type="FULLY_SYNTHETIC_KG",
        original_source="j_rqs/process_examples.synthetic_process_rules",
        extension_notes=(
            "routes actually generated through feature matching, prerequisite "
            "completion, precedence and resource filtering"
        ),
        generation_seed=0,
    )
    kg_variants = create_paired_variants(kg_master)
    kg_outcome = solve_recovery_instance(
        kg_variants["D"].instance,
        RecoverySolverConfig(
            time_limit_s=5.0, workers=1, random_seed=0
        ),
    )
    kg_alns_result = run_kg_alns(
        kg_variants["D"].instance,
        KGALNSConfig(
            total_time_limit_s=0.5,
            max_iterations=3,
            repair_time_limit_s=0.1,
            neighborhood_size=2,
            enabled_operators=("random", "critical_path", "fusion"),
            seed=7,
        ),
        initial_solution=kg_outcome.solution,
    )
    write_json(
        HERE / "knowledge_graph" / "route_generation_and_solver_import.json",
        {
            "source_type": "FULLY_SYNTHETIC_KG",
            "job_route_counts": {
                str(job_id): len(result.candidates)
                for job_id, result in generated_routes.items()
            },
            "excluded": {
                str(job_id): list(result.excluded)
                for job_id, result in generated_routes.items()
            },
            "instance_hash": kg_master.instance_hash,
            "cpsat": {
                "status": kg_outcome.status,
                "makespan": kg_outcome.makespan,
                "recovery_count": kg_outcome.recovery_count,
                "validation_ok": not validate_recovery_solution(
                    kg_variants["D"].instance, kg_outcome.solution
                )
                if kg_outcome.solution is not None else False,
            },
            "kg_alns": {
                "status": kg_alns_result.status,
                "makespan": kg_alns_result.best_solution.reported_makespan,
                "recovery_count": (
                    kg_alns_result.best_solution.reported_recovery_count
                ),
                "validation_ok": not kg_alns_result.validation_issues,
            },
        },
    )
    write_master(
        HERE / "knowledge_graph" / "master.json", kg_master
    )
    peng_payload = load_peng_public_dataset(
        ROOT
        / "work"
        / "m3_recheck"
        / "public_instances"
        / "public_dataset.json"
    )
    write_json(
        HERE / "public" / "peng_job1_operation_table.json",
        {
            "source": "PengZX1037/New_Instances_IPPS",
            "job_id": 1,
            "topology_available": False,
            "note": (
                "Original operation-machine-time table only. No legal route "
                "or qualification data was invented."
            ),
            "operations": {
                str(operation): [list(option) for option in options]
                for operation, options in adapt_peng_operation_table(
                    peng_payload, 1
                ).items()
            },
        },
    )
    fjsp_fixture = parse_standard_fjsp_text(
        "2 3 2 2 1 3 2 4 1 3 2 1 1 1 5",
        instance_id="FJSP_FORMAT_FIXTURE",
        source_reference="local non-public adapter test",
        source_type="FORMAT_TEST_FIXTURE_NOT_PUBLIC",
    )
    fjsp_outcome = solve_recovery_instance(
        fjsp_fixture, joint_protocol
    )
    write_instance_record(
        HERE / "public" / "fjsp_format_fixture.json",
        fjsp_fixture,
        master_id="FJSP_FORMAT_FIXTURE",
        source_type="FORMAT_TEST_FIXTURE_NOT_PUBLIC",
        extension_notes=(
            "Format-only fixture; it is not copied from Hurink or another "
            "public benchmark."
        ),
    )
    write_json(
        HERE / "public" / "fjsp_format_fixture_result.json",
        {
            "status": fjsp_outcome.status,
            "makespan": fjsp_outcome.makespan,
            "validation_ok": (
                fjsp_outcome.solution is not None
                and not validate_recovery_solution(
                    fjsp_fixture, fjsp_outcome.solution
                )
            ),
        },
    )
    write_json(
        HERE / "validation_summary.json",
        {
            "benchmark_inventory_entries": len(inventory.entries),
            "master": {
                "instance_id": master.master_id,
                "instance_hash": master.instance_hash,
                "num_jobs": master.instance.num_jobs,
                "num_machines": master.instance.num_machines,
            },
            "paired": pair_validation,
            "nested_membership": {
                key: {"ok": value[0], "errors": list(value[1])}
                for key, value in nested_membership.items()
            },
            "budget_limits": list(budgets),
            "effective_budget_master_hash": (
                effective_budget_master.instance_hash
            ),
            "knowledge_graph_input_executed": True,
        },
    )
    result_rows = {
        row["case_id"]: row
        for row in read_jsonl(HERE / "solver_results.jsonl")
    }
    pair_cmax = {
        key: result_rows[f"PAIRED_{key}"]["makespan"]
        for key in ("A", "B", "C", "D")
    }
    effective_cmax = {
        budget: result_rows[f"BUDGET_EFFECT_{budget}"]["makespan"]
        for budget in (0, 1, 2, 3)
    }
    small_scale_checks = {
        "all_solver_results_valid": all(
            row["validation_ok"] for row in result_rows.values()
        ),
        "paired_optimal_cmax": pair_cmax,
        "paired_cmax_ordered": (
            pair_cmax["B"] <= pair_cmax["A"]
            and pair_cmax["C"] <= pair_cmax["A"]
            and pair_cmax["D"] <= pair_cmax["B"]
            and pair_cmax["D"] <= pair_cmax["C"]
        ),
        "effective_budget_optimal_cmax": effective_cmax,
        "effective_budget_nonincreasing": all(
            effective_cmax[left] >= effective_cmax[right]
            for left, right in ((0, 1), (1, 2), (2, 3))
        ),
        "nested_membership_ok": all(
            result[0] for result in nested_membership.values()
        ),
        "sharing_comparison": sharing_records["comparison"],
    }
    write_json(HERE / "small_scale_checks.json", small_scale_checks)
    manifest_rows = []
    for path in sorted(HERE.glob("*/*.json")):
        if path.name in (
            "benchmark_inventory.json",
            "validation_summary.json",
        ):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "instance" not in payload:
            continue
        instance = payload["instance"]
        manifest_rows.append({
            "path": str(path.relative_to(HERE)),
            "instance_id": instance["instance_id"],
            "instance_hash": payload.get("instance_hash", ""),
            "source_type": payload.get(
                "source_type", instance.get("tags", [""])[0]
            ),
            "recovery_limit": instance["recovery_limit"],
            "jobs": len(instance["jobs"]),
            "machines": len(instance["machines"]),
            "routes": sum(
                len(job["routes"]) for job in instance["jobs"]
            ),
            "operations": sum(
                len(route["operations"])
                for job in instance["jobs"]
                for route in job["routes"]
            ),
        })
    with (HERE / "instance_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(
        json.dumps(
            json.loads(
                (HERE / "validation_summary.json").read_text(
                    encoding="utf-8"
                )
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
