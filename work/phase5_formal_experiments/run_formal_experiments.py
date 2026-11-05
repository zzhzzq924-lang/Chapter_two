"""Resumable, outcome-agnostic Phase 5E formal experiment runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from j_rqs.paired_instance_generator import (
    build_master_from_instance,
    create_paired_variants,
    preconfigure_qualifications,
    validate_paired_variants,
)
from j_rqs.phase5_experiments import (
    ABLATION_ALGORITHMS,
    COMPARISON_ALGORITHMS,
    ExperimentProtocol,
    append_result_jsonl,
    load_completed_run_ids,
    load_shared_initial,
    make_run_id,
    prepare_shared_initial,
    read_jsonl,
    run_one_experiment,
    write_shared_initial,
)
from j_rqs.phase5_generator import instance_hash, instance_to_dict
from j_rqs.phase5e_experiments import (
    ABLATION_SEEDS,
    FIXED_SEEDS,
    HURINK_BUDGETS,
    HURINK_FORMAL_CASES,
    KIM_ABLATION_IDS,
    KIM_ALGORITHM_IDS,
    KIM_FORMAL_IDS,
    KIM_SHARING_BUDGETS,
    build_hurink_case,
    build_kim_case,
    environment_record,
    formal_plan,
    instance_statistics,
    kim_path,
    same_independent_shared_base,
    sha256_file,
)
from j_rqs.recovery_model import RecoveryInstance
from j_rqs.recovery_solver import RecoverySolverConfig


RAW = HERE / "raw"
INSTANCES = HERE / "instances"
INITIALS = HERE / "initials"
LOGS = HERE / "logs"
FAILURES = HERE / "failures.jsonl"


def ensure_dirs() -> None:
    for path in (RAW, INSTANCES, INITIALS, LOGS):
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def append_failure(stage: str, case_id: str, error: BaseException) -> None:
    append_result_jsonl(
        FAILURES,
        {
            "run_id": (
                f"FAILURE|{stage}|{case_id}|"
                f"{time.time_ns()}"
            ),
            "stage": stage,
            "case_id": case_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        },
    )


def save_instance(
    instance: RecoveryInstance,
    relative_path: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    payload = instance_to_dict(instance)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != instance_hash(instance):
        raise RuntimeError(f"{instance.instance_id}: instance hash mismatch")
    write_json(
        INSTANCES / relative_path,
        {
            "instance_id": instance.instance_id,
            "instance_hash": digest,
            "statistics": instance_statistics(instance),
            "metadata": metadata,
            "instance": payload,
        },
    )
    return {
        "instance_id": instance.instance_id,
        "instance_hash": digest,
        "instance_file": f"instances/{relative_path}",
        "statistics": instance_statistics(instance),
    }


def append_once(
    path: Path,
    record: dict[str, Any],
) -> bool:
    completed = load_completed_run_ids(path)
    if record["run_id"] in completed:
        return False
    append_result_jsonl(path, record)
    return True


def existing_record(path: Path, run_id: str) -> dict[str, Any] | None:
    for record in read_jsonl(path):
        if record.get("run_id") == run_id:
            return record
    return None


def run_cpsat_record(
    stage: str,
    path: Path,
    instance: RecoveryInstance,
    statistics: dict[str, Any],
    *,
    time_limit_s: float,
    seed: int,
    variant: str = "",
) -> dict[str, Any]:
    protocol = ExperimentProtocol(
        total_time_limit_s=float(time_limit_s),
        shared_initial_time_limit_s=min(1.0, float(time_limit_s)),
        max_iterations=0,
        repair_time_limit_s=min(1.0, float(time_limit_s)),
        neighborhood_size=1,
        workers=1,
    )
    run_id = make_run_id(
        instance_hash(instance),
        COMPARISON_ALGORITHMS[0],
        protocol,
        seed,
        stage,
        variant,
    )
    completed = existing_record(path, run_id)
    if completed is not None:
        return completed
    record = run_one_experiment(
        instance,
        instance_hash(instance),
        statistics,
        COMPARISON_ALGORITHMS[0],
        protocol,
        seed,
        experiment_group=stage,
        variant=variant,
    )
    record["public_or_synthetic_source"] = instance.tags
    record["formal_total_budget_s"] = float(time_limit_s)
    append_once(path, record)
    if record.get("status") == "PRE_INFEASIBLE":
        raise RuntimeError(
            f"{stage}/{instance.instance_id}: B=0 base unexpectedly pre-infeasible"
        )
    if (
        record.get("best_solution") is not None
        and not record.get("validation_ok")
    ):
        raise RuntimeError(
            f"{stage}/{instance.instance_id}: independent validation failed: "
            f"{record.get('violations')}"
        )
    return record


def run_hurink_budget_experiment() -> None:
    print("[E1] Hurink qualification budget and flexibility", flush=True)
    path = RAW / "e1_hurink_budget.jsonl"
    source_rows = []
    validations = []
    for name, family in HURINK_FORMAL_CASES:
        from j_rqs.phase5e_experiments import hurink_paths

        base_path, flexible_path = hurink_paths(name, family)
        source_rows.extend([
            {
                "benchmark": name,
                "family": "sdata",
                "path": str(base_path),
                "sha256": sha256_file(base_path),
                "citation": (
                    "Hurink benchmark data; Omega 144 (2026) 103591 "
                    "qualification construction"
                ),
            },
            {
                "benchmark": name,
                "family": family,
                "path": str(flexible_path),
                "sha256": sha256_file(flexible_path),
                "citation": (
                    "Hurink benchmark data; Omega 144 (2026) 103591 "
                    "Section 2.3.1"
                ),
            },
        ])
        for budget in HURINK_BUDGETS:
            build = build_hurink_case(name, family, budget)
            instance = build.instance
            stats = instance_statistics(instance)
            saved = save_instance(
                instance,
                f"e1/{family}/{name}_B{budget}.json",
                {
                    "experiment": "E1",
                    "benchmark": name,
                    "family": family,
                    "public_source": str(flexible_path),
                    "sdata_original_machine_source": str(base_path),
                    "extension": "OMEGA_HURINK_E_Q_UNIT_COST",
                    "audit": build.audit,
                },
            )
            validations.append(saved)
            seconds = 60 if instance.num_jobs <= 10 else 120
            try:
                run_cpsat_record(
                    "E1_HURINK_BUDGET_FLEXIBILITY",
                    path,
                    instance,
                    stats,
                    time_limit_s=seconds,
                    seed=1001,
                    variant=f"{family}|B{budget}",
                )
            except Exception as error:
                append_failure(
                    "E1_HURINK_BUDGET_FLEXIBILITY",
                    f"{name}-{family}-B{budget}",
                    error,
                )
                raise
        print(
            f"[E1] completed {name}/{family}",
            flush=True,
        )
    write_json(HERE / "e1_source_manifest.json", source_rows)
    write_json(HERE / "e1_instance_index.json", validations)


def run_ipps_paired_experiment() -> None:
    print("[E2] Kim A-D route/recovery pairing", flush=True)
    path = RAW / "e2_ipps_paired.jsonl"
    index_rows = []
    validation_rows = []
    for index in KIM_FORMAL_IDS:
        source = kim_path(index)
        build = build_kim_case(index, "shared", 3)
        master = build_master_from_instance(
            build.instance,
            source_type="SYNTHETIC_QUALIFICATION_EXTENSION",
            original_source=str(source),
            extension_notes=(
                "Kim OR/JOIN and processing data are public; qualifications "
                "and E/Q states are synthetic controlled extensions."
            ),
            generation_seed=2000 + index,
            metadata={
                "benchmark": f"Kim{index:02d}",
                "source_sha256": sha256_file(source),
                "qualification_mode": "shared",
            },
        )
        variants = create_paired_variants(master, recovery_limit=3)
        validation = validate_paired_variants(master, variants)
        if not validation["ok"]:
            raise RuntimeError(
                f"Kim{index:02d}: A-D pairing failed: {validation['errors']}"
            )
        validation_rows.append({
            "benchmark": f"Kim{index:02d}",
            "source_path": str(source),
            "source_sha256": sha256_file(source),
            "citation": "Kim IPPS benchmark in ipps-drl",
            **validation,
            "build_audit": build.audit,
        })
        for key in ("A", "B", "C", "D"):
            variant = variants[key]
            saved = save_instance(
                variant.instance,
                f"e2/kim{index:02d}_{key}.json",
                {
                    "experiment": "E2",
                    "benchmark": f"Kim{index:02d}",
                    "variant": key,
                    "source_sha256": sha256_file(source),
                    "master_hash": master.instance_hash,
                    "pair_validation": validation,
                    "source_type": master.source_type,
                    "extension_notes": master.extension_notes,
                },
            )
            index_rows.append(saved)
            run_cpsat_record(
                "E2_IPPS_ROUTE_RECOVERY_PAIR",
                path,
                variant.instance,
                saved["statistics"],
                time_limit_s=60.0,
                seed=1002 + index,
                variant=key,
            )
        print(f"[E2] completed Kim{index:02d}", flush=True)
    write_json(HERE / "e2_pair_validation.json", validation_rows)
    write_json(HERE / "e2_instance_index.json", index_rows)


def _preconfigured_record(
    base_record: dict[str, Any],
    *,
    instance: RecoveryInstance,
    selected: tuple[tuple[str, int], ...],
) -> dict[str, Any]:
    row = json.loads(json.dumps(base_record, ensure_ascii=False))
    row["strategy"] = "preconfigured"
    row["preconfigured_pairs"] = [list(pair) for pair in selected]
    row["preconfigured_count"] = len(selected)
    row["total_qualification_budget_used"] = (
        len(selected) + int(row.get("recovery_count") or 0)
    )
    row["joint_optimized_recovery_count"] = row.get("recovery_count")
    row["instance_id"] = instance.instance_id
    row["instance_hash"] = instance_hash(instance)
    row["run_id"] = (
        "PRE|"
        + row["run_id"].split("|", 1)[1]
        + "|PRECONFIGURED"
    )
    return row


def run_sharing_experiment() -> None:
    print("[E3] independent versus shared qualifications", flush=True)
    path = RAW / "e3_sharing.jsonl"
    preconfig_path = RAW / "e3_preconfigured.jsonl"
    equivalence_rows = []
    index_rows = []
    for index in KIM_FORMAL_IDS:
        source = kim_path(index)
        for mode in ("independent", "shared"):
            for budget in KIM_SHARING_BUDGETS:
                build = build_kim_case(index, mode, budget)
                instance = build.instance
                saved = save_instance(
                    instance,
                    f"e3/kim{index:02d}_{mode}_B{budget}.json",
                    {
                        "experiment": "E3",
                        "benchmark": f"Kim{index:02d}",
                        "category_mode": mode,
                        "source_path": str(source),
                        "source_sha256": sha256_file(source),
                        "audit": build.audit,
                        "extension": (
                            "SYNTHETIC_QUALIFICATION_EXTENSION; exact "
                            "candidate/E/Q capability equivalence only"
                        ),
                    },
                )
                index_rows.append(saved)
        for budget in KIM_SHARING_BUDGETS:
            independent = build_kim_case(
                index, "independent", budget
            ).instance
            shared = build_kim_case(index, "shared", budget).instance
            ok, errors = same_independent_shared_base(independent, shared)
            equivalence_rows.append({
                "benchmark": f"Kim{index:02d}",
                "budget": budget,
                "ok": ok,
                "errors": list(errors),
                "independent_categories": len(independent.categories),
                "shared_categories": len(shared.categories),
            })
            if not ok:
                raise RuntimeError(
                    f"Kim{index:02d}/B{budget}: independent-shared mismatch: "
                    f"{errors}"
                )
        for budget in KIM_SHARING_BUDGETS:
            for mode in ("independent", "shared"):
                instance = build_kim_case(index, mode, budget).instance
                run_cpsat_record(
                    "E3_INDEPENDENT_VS_SHARED",
                    path,
                    instance,
                    instance_statistics(instance),
                    time_limit_s=60.0,
                    seed=1003 + index,
                    variant=f"{mode}|B{budget}",
                )
        joint_budget = 3
        shared = build_kim_case(index, "shared", joint_budget).instance
        preconfigured, selected = preconfigure_qualifications(
            shared,
            budget=joint_budget,
            instance_id=f"KIM{index:02d}_SHARED_PRECONFIGURED_B{joint_budget}",
        )
        saved_pre = save_instance(
            preconfigured,
            f"e3/kim{index:02d}_preconfigured_B{joint_budget}.json",
            {
                "experiment": "E3",
                "benchmark": f"Kim{index:02d}",
                "strategy": "preconfigured",
                "selected_pairs": [list(pair) for pair in selected],
                "source_sha256": sha256_file(source),
            },
        )
        index_rows.append(saved_pre)
        pre_record = run_cpsat_record(
            "E3_PRECONFIGURED_STRATEGY",
            preconfig_path,
            preconfigured,
            instance_statistics(preconfigured),
            time_limit_s=60.0,
            seed=1003 + index,
            variant=f"preconfigured|B{joint_budget}",
        )
        pre_record = _preconfigured_record(
            pre_record,
            instance=preconfigured,
            selected=selected,
        )
        # The base record was already appended; replace the sidecar derived row.
        # The runner-level analysis uses the sidecar and joint raw record.
        append_once(preconfig_path.with_suffix(".derived.jsonl"), pre_record)
        print(f"[E3] completed Kim{index:02d}", flush=True)
    write_json(HERE / "e3_equivalence.json", equivalence_rows)
    write_json(HERE / "e3_instance_index.json", index_rows)


def _reserve_search_protocol(
    total_budget_s: float,
    initial_elapsed_s: float,
    initial_limit_s: float,
) -> ExperimentProtocol:
    search_budget = max(0.05, float(total_budget_s) - float(initial_elapsed_s))
    return ExperimentProtocol(
        total_time_limit_s=search_budget,
        shared_initial_time_limit_s=float(initial_limit_s),
        max_iterations=500,
        repair_time_limit_s=min(2.0, max(0.05, search_budget / 4.0)),
        neighborhood_size=3,
        weight_update_period=5,
        reaction_factor=0.3,
        initial_temperature_cmax=20.0,
        initial_temperature_recovery=2.0,
        cooling_rate=0.98,
        stagnation_threshold=12,
        workers=1,
    )


def _run_alns(
    stage: str,
    path: Path,
    instance: RecoveryInstance,
    statistics: dict[str, Any],
    algorithm,
    initial,
    total_budget_s: float,
    seed: int,
    variant: str,
    initial_limit_s: float,
) -> dict[str, Any]:
    protocol = _reserve_search_protocol(
        total_budget_s, initial.time_s, initial_limit_s
    )
    run_id = make_run_id(
        instance_hash(instance),
        algorithm,
        protocol,
        seed,
        stage,
        variant,
    )
    completed = existing_record(path, run_id)
    if completed is not None:
        return completed
    record = run_one_experiment(
        instance,
        instance_hash(instance),
        statistics,
        algorithm,
        protocol,
        seed,
        experiment_group=stage,
        shared_initial=initial,
        variant=variant,
    )
    record["formal_total_budget_s"] = float(total_budget_s)
    record["effective_search_budget_s"] = protocol.total_time_limit_s
    record["public_or_synthetic_source"] = instance.tags
    append_once(path, record)
    if not record.get("validation_ok"):
        raise RuntimeError(
            f"{stage}/{instance.instance_id}/{algorithm.name}: validation "
            f"failed: {record.get('violations')}"
        )
    return record


def run_algorithm_experiment() -> None:
    print("[E4a] CP-SAT and three ALNS variants", flush=True)
    path = RAW / "e4_algorithms.jsonl"
    index_rows = []
    for index in KIM_ALGORITHM_IDS:
        build = build_kim_case(index, "shared", 3)
        instance = build.instance
        saved = save_instance(
            instance,
            f"e4/kim{index:02d}_algorithm_B3.json",
            {
                "experiment": "E4a",
                "benchmark": f"Kim{index:02d}",
                "source_path": str(kim_path(index)),
                "source_sha256": sha256_file(kim_path(index)),
                "audit": build.audit,
                "frozen_algorithm_instance": True,
            },
        )
        index_rows.append(saved)
        initial_protocol = ExperimentProtocol(
            total_time_limit_s=30.0,
            shared_initial_time_limit_s=10.0,
            max_iterations=500,
            repair_time_limit_s=2.0,
            neighborhood_size=3,
            workers=1,
        )
        initial_path = INITIALS / f"e4_kim{index:02d}.json"
        if initial_path.exists():
            initial = load_shared_initial(initial_path)
            if initial.instance_hash != instance_hash(instance):
                raise RuntimeError(
                    f"Kim{index:02d}: shared initial hash differs"
                )
        else:
            initial = prepare_shared_initial(
                instance,
                initial_protocol,
                seed=1000 + index,
                instance_hash=instance_hash(instance),
            )
        write_shared_initial(initial_path, initial)
        if initial.solution is None:
            append_failure(
                "E4_ALGORITHM_COMPARISON",
                f"Kim{index:02d}-initial",
                RuntimeError(
                    f"shared initial unavailable: {initial.issues}"
                ),
            )
        run_cpsat_record(
            "E4_ALGORITHM_COMPARISON",
            path,
            instance,
            saved["statistics"],
            time_limit_s=30.0,
            seed=1001,
            variant="ALGORITHM=BASELINE_CP_SAT",
        )
        if initial.solution is not None:
            for algorithm in COMPARISON_ALGORITHMS[1:]:
                for seed in FIXED_SEEDS:
                    _run_alns(
                        "E4_ALGORITHM_COMPARISON",
                        path,
                        instance,
                        saved["statistics"],
                        algorithm,
                        initial,
                        30.0,
                        seed,
                        variant="ALGORITHM",
                        initial_limit_s=10.0,
                    )
        print(f"[E4a] completed Kim{index:02d}", flush=True)
    write_json(HERE / "e4a_instance_index.json", index_rows)


def run_ablation_experiment() -> None:
    print("[E4b] operator ablation", flush=True)
    path = RAW / "e4_ablation.jsonl"
    method_by_name = {
        algorithm.name: algorithm
        for algorithm in (
            COMPARISON_ALGORITHMS[3],
            *ABLATION_ALGORITHMS,
        )
    }
    index_rows = []
    for index in KIM_ABLATION_IDS:
        build = build_kim_case(index, "shared", 3)
        instance = build.instance
        saved = save_instance(
            instance,
            f"e4/kim{index:02d}_ablation_B3.json",
            {
                "experiment": "E4b",
                "benchmark": f"Kim{index:02d}",
                "source_path": str(kim_path(index)),
                "source_sha256": sha256_file(kim_path(index)),
                "audit": build.audit,
                "frozen_ablation_instance": True,
            },
        )
        index_rows.append(saved)
        initial_protocol = ExperimentProtocol(
            total_time_limit_s=8.0,
            shared_initial_time_limit_s=3.0,
            max_iterations=500,
            repair_time_limit_s=1.0,
            neighborhood_size=3,
            workers=1,
        )
        initial_path = INITIALS / f"e4_ablation_kim{index:02d}.json"
        if initial_path.exists():
            initial = load_shared_initial(initial_path)
            if initial.instance_hash != instance_hash(instance):
                raise RuntimeError(
                    f"Kim{index:02d}: ablation initial hash differs"
                )
        else:
            initial = prepare_shared_initial(
                instance,
                initial_protocol,
                seed=2000 + index,
                instance_hash=instance_hash(instance),
            )
            write_shared_initial(initial_path, initial)
        if initial.solution is None:
            append_failure(
                "E4_OPERATOR_ABLATION",
                f"Kim{index:02d}-initial",
                RuntimeError(
                    f"shared initial unavailable: {initial.issues}"
                ),
            )
            continue
        for method_name in (
            "KG-ALNS",
            "Abl-NoKnowledge",
            "Abl-FixedWeights",
            "Abl-NoQualificationSharing",
            "Abl-NoRecoveryBudget",
            "Abl-NoCriticalPath",
            "Abl-NoBottleneck",
            "Abl-StrictLocal",
        ):
            algorithm = method_by_name[method_name]
            for seed in ABLATION_SEEDS:
                _run_alns(
                    "E4_OPERATOR_ABLATION",
                    path,
                    instance,
                    saved["statistics"],
                    algorithm,
                    initial,
                    8.0,
                    seed,
                    variant=method_name,
                    initial_limit_s=3.0,
                )
        print(f"[E4b] completed Kim{index:02d}", flush=True)
    write_json(HERE / "e4b_instance_index.json", index_rows)


def prepare_and_freeze() -> None:
    ensure_dirs()
    plan_path = HERE / "frozen_protocol.json"
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        expected = formal_plan()
        if existing != expected:
            raise RuntimeError(
                "frozen_protocol.json differs from code; refusing to change "
                "the pre-specified experiment plan"
            )
    else:
        write_json(plan_path, formal_plan())
    write_json(HERE / "environment.json", environment_record())


STAGES: dict[str, Callable[[], None]] = {
    "freeze": lambda: None,
    "e1": run_hurink_budget_experiment,
    "e2": run_ipps_paired_experiment,
    "e3": run_sharing_experiment,
    "e4a": run_algorithm_experiment,
    "e4b": run_ablation_experiment,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=("all", *STAGES),
        help="Frozen protocol stage to execute; completed run ids are skipped.",
    )
    args = parser.parse_args()
    prepare_and_freeze()
    selected = STAGES if args.stage == "all" else {args.stage: STAGES[args.stage]}
    for name, function in selected.items():
        started = time.perf_counter()
        print(
            f"[START] {name} at {time.strftime('%Y-%m-%d %H:%M:%S')}",
            flush=True,
        )
        try:
            function()
        except Exception as error:
            append_failure(name, f"STAGE_{name}", error)
            raise
        print(
            f"[DONE] {name} in {time.perf_counter() - started:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
