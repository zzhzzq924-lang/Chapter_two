"""Stage-5K search-efficiency experiment runner.

This runner is deliberately outside :mod:`j_rqs`: it reuses the frozen
Phase-5J instance snapshots and AlgorithmSpec definitions without changing
KG-ALNS decisions.  One JSONL record is flushed after every run and can be
resumed by run_id.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PHASE5J = ROOT / "work" / "phase5_formal_experiments_v3"
MATRIX = PHASE5J / "experiment_matrix.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PHASE5J))

from j_rqs.phase5_experiments import (  # noqa: E402
    AlgorithmSpec,
    ExperimentProtocol,
    SharedInitial,
    prepare_shared_initial,
    run_one_experiment,
    solution_from_result_payload,
)
from j_rqs.phase5e_experiments import instance_statistics  # noqa: E402
from j_rqs.phase5_generator import instance_hash  # noqa: E402
from j_rqs.recovery_validation import validate_recovery_solution  # noqa: E402
from run_formal_v3 import _alg_spec, _case_instance  # noqa: E402


TIME_METHODS = (
    "KG-ALNS-V3",
    "Ordinary-ALNS-V3",
    "Random-ALNS-V3",
    "Abl-NoKnowledge-V3",
)
ITERATION_METHODS = (
    "KG-ALNS-V3",
    "Ordinary-ALNS-V3",
    "Random-ALNS-V3",
)
TIME_BUDGETS = (8.0, 60.0, 180.0, 300.0)
ITERATION_BUDGETS = (20, 50, 100)
SEEDS = (101, 102, 103, 104, 105)
ALL_KIM_CASES = tuple(f"KIM{i:02d}_SHARED_B3_SHARED" for i in range(1, 7))
ITERATION_DEFAULT_CASES = (
    "KIM01_SHARED_B3_SHARED",
    "KIM02_SHARED_B3_SHARED",
    "KIM03_SHARED_B3_SHARED",
    "KIM05_SHARED_B3_SHARED",
)


def canonical_hash(payload: dict[str, Any]) -> str:
    material = dict(payload)
    material.pop("protocol_hash", None)
    return hashlib.sha256(
        json.dumps(material, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _read_matrix_rows() -> dict[str, dict[str, str]]:
    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("group") == "A" and row.get("case_id") in ALL_KIM_CASES:
            # Use the canonical KG row's instance path where available.  All
            # A rows point to the same frozen snapshot for a Kim case.
            if row.get("configuration") == "KG-ALNS-V3":
                result[row["case_id"]] = row
    missing = sorted(set(ALL_KIM_CASES) - set(result))
    if missing:
        raise RuntimeError(f"missing frozen Kim rows: {missing}")
    return result


def _time_protocol(seconds: float) -> tuple[ExperimentProtocol, float]:
    initial = min(5.0, max(0.1, seconds * 0.25))
    search_budget = max(0.05, seconds - initial)
    protocol = ExperimentProtocol(
        total_time_limit_s=search_budget,
        shared_initial_time_limit_s=initial,
        max_iterations=0 if search_budget <= 1.0 else max(20, int(search_budget * 20)),
        repair_time_limit_s=min(1.0, max(0.05, seconds * 0.1)),
        neighborhood_size=3,
        weight_update_period=5,
        workers=1,
    )
    return protocol, initial


def _protocol_for_initial(seconds: float) -> ExperimentProtocol:
    """Build the common-initial protocol used by the frozen V3 runner."""
    initial_limit = min(5.0, max(0.1, float(seconds) * 0.25))
    return ExperimentProtocol(
        total_time_limit_s=float(seconds),
        shared_initial_time_limit_s=initial_limit,
        max_iterations=0 if seconds <= 1.0 else max(20, int(seconds * 20)),
        repair_time_limit_s=min(1.0, max(0.05, float(seconds) * 0.1)),
        neighborhood_size=3,
        weight_update_period=5,
        workers=1,
    )


def _iteration_protocol(max_iterations: int, safety_limit: float) -> ExperimentProtocol:
    # The 1-second local repair cap is the same cap used by the long Phase-5J
    # V3 protocol.  Only the stopping condition changes across 20/50/100.
    return ExperimentProtocol(
        total_time_limit_s=float(safety_limit),
        shared_initial_time_limit_s=5.0,
        max_iterations=int(max_iterations),
        repair_time_limit_s=1.0,
        neighborhood_size=3,
        weight_update_period=5,
        workers=1,
    )


def _initial_key(case_id: str, mode: str, budget: float | int) -> str:
    return f"{mode}|{case_id}|{budget}"


def _load_initial(
    instance, protocol: ExperimentProtocol, *, seed: int = 0,
    cache: dict[str, SharedInitial], cache_key: str,
) -> SharedInitial:
    if cache_key not in cache:
        cache[cache_key] = prepare_shared_initial(
            instance, protocol, seed=seed, instance_hash=instance_hash(instance)
        )
    return cache[cache_key]


def _lex_key(cmax: Any, recovery: Any) -> tuple[float, float] | None:
    try:
        return (float(cmax), float(recovery))
    except (TypeError, ValueError):
        return None


def _trace_metrics(record: dict[str, Any], initial: SharedInitial) -> dict[str, Any]:
    trace = list(record.get("trace") or [])
    iterations = len(trace)
    association_times = [float(t.get("association_time_s", 0.0) or 0.0) for t in trace]
    selection_times = [float(t.get("selection_time_s", 0.0) or 0.0) for t in trace]
    repair_times = [float(t.get("repair_time_s", 0.0) or 0.0) for t in trace]
    validation_times = [float(t.get("validation_time_s", 0.0) or 0.0) for t in trace]
    acceptance_times = [float(t.get("acceptance_time_s", 0.0) or 0.0) for t in trace]
    iteration_times = [float(t.get("iteration_time_s", 0.0) or 0.0) for t in trace]
    operator_calls = Counter(str(t.get("operator")) for t in trace)
    operator_best = Counter(
        str(t.get("operator")) for t in trace if bool(t.get("best_updated"))
    )
    operator_repair_success = Counter(
        str(t.get("operator")) for t in trace if bool(t.get("candidate_feasible"))
    )
    current_improvements = 0
    best_updates = 0
    repair_successes = 0
    first_feasible_search: float | None = None
    best_last_search: float | None = None
    for item in trace:
        feasible = bool(item.get("candidate_feasible"))
        if feasible:
            repair_successes += 1
            if first_feasible_search is None:
                first_feasible_search = float(item.get("cumulative_time_s", 0.0) or 0.0)
        candidate_key = _lex_key(item.get("candidate_cmax"), item.get("candidate_recovery_count"))
        current_key = _lex_key(item.get("current_cmax_before"), item.get("current_recovery_before"))
        if candidate_key is not None and current_key is not None and candidate_key < current_key:
            current_improvements += 1
        if bool(item.get("best_updated")):
            best_updates += 1
            best_last_search = float(item.get("cumulative_time_s", 0.0) or 0.0)
    initial_time = float(initial.time_s if initial else 0.0)
    total_search = float(record.get("actual_time_s", 0.0) or 0.0)
    return {
        "effective_iterations": iterations,
        "neighborhood_repair_calls": iterations,
        "repair_successes": repair_successes,
        "current_improvement_count": current_improvements,
        "best_update_count": best_updates,
        "no_best_improvement_count": iterations - best_updates,
        "first_feasible_time_s": (initial_time + first_feasible_search
                                   if first_feasible_search is not None else (initial_time if initial.validation_ok else None)),
        "best_last_improvement_time_s": (initial_time + best_last_search
                                          if best_last_search is not None else (initial_time if initial.validation_ok else None)),
        "knowledge_analysis_calls": sum(bool(t.get("knowledge_analysis_enabled")) for t in trace),
        "knowledge_analysis_time_s": sum(association_times),
        "neighborhood_selection_time_s": sum(selection_times),
        "local_repair_time_s": sum(repair_times),
        "validation_time_s": sum(validation_times),
        "acceptance_weight_time_s": sum(acceptance_times),
        "iteration_time_s_sum": sum(iteration_times),
        "other_search_time_s": max(0.0, total_search - sum(iteration_times)),
        "avg_iteration_time_s": (sum(iteration_times) / iterations if iterations else None),
        "avg_success_improvement_time_s": (total_search / best_updates if best_updates else None),
        "operator_calls": dict(sorted(operator_calls.items())),
        "operator_best_updates": dict(sorted(operator_best.items())),
        "operator_repair_successes": dict(sorted(operator_repair_success.items())),
    }


def _record_run(
    *, mode: str, budget: float | int, case_id: str, row: dict[str, str],
    algorithm_name: str, seed: int, instance, source_kind: str, source_path: Path,
    protocol: ExperimentProtocol, initial: SharedInitial,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        spec: AlgorithmSpec = _alg_spec(algorithm_name)
        stats = instance_statistics(instance)
        raw = run_one_experiment(
            instance, instance_hash(instance), stats, spec, protocol, int(seed),
            experiment_group="K", shared_initial=initial, variant=mode,
        )
        elapsed = time.perf_counter() - started
        result = dict(raw)
        result.update({
            "phase": mode,
            "case_id": case_id,
            "instance_id": instance.instance_id,
            "instance_source_path": str(source_path),
            "instance_source_kind": source_kind,
            "algorithm": algorithm_name,
            "seed": int(seed),
            "budget_value": budget,
            "iteration_budget": budget if mode == "iteration_budget" else None,
            "protocol": protocol.as_dict(),
            "protocol_hash": canonical_hash(protocol.as_dict()),
            "runner_wall_time_s": elapsed,
            "initial_status": initial.status,
            "initial_validation_ok": initial.validation_ok,
        })
        result.update(_trace_metrics(result, initial))
        result["time_budget_s"] = budget if mode == "time_budget" else None
        result["completed_ok"] = bool(result.get("validation_ok"))
        return result
    except Exception as exc:  # preserve failures as data for resumable batches
        elapsed = time.perf_counter() - started
        return {
            "phase": mode, "case_id": case_id, "instance_id": instance.instance_id,
            "algorithm": algorithm_name, "seed": int(seed), "budget_value": budget,
            "time_budget_s": budget if mode == "time_budget" else None,
            "iteration_budget": budget if mode == "iteration_budget" else None,
            "status": "FAILED", "validation_ok": False, "completed_ok": False,
            "error_type": type(exc).__name__, "error": str(exc),
            "runner_wall_time_s": elapsed, "trace": [],
            "instance_source_path": str(source_path),
        }


def _flatten(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, ensure_ascii=False, sort_keys=True)
        if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def _append_jsonl_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    csv_path = path.with_suffix(".csv")
    flat = [_flatten(row) for row in rows]
    fields: list[str] = []
    for row in flat:
        for key in row:
            if key not in fields:
                fields.append(key)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def run_batch(
    mode: str, cases: tuple[str, ...], budgets: tuple[float | int, ...],
    methods: tuple[str, ...], seeds: tuple[int, ...], output: Path,
    safety_limit: float,
) -> dict[str, Any]:
    matrix = _read_matrix_rows()
    existing: dict[str, dict[str, Any]] = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("run_id"):
                    existing[str(row["run_id"])] = row
    initial_cache: dict[str, SharedInitial] = {}
    rows = list(existing.values())
    for case_id in cases:
        matrix_row = matrix[case_id]
        instance, source_kind, source_path = _case_instance(matrix_row)
        for budget in budgets:
            if mode == "time_budget":
                protocol, _ = _time_protocol(float(budget))
                initial_protocol = _protocol_for_initial(float(budget))
                initial = _load_initial(
                    instance, initial_protocol, cache=initial_cache,
                    cache_key=_initial_key(case_id, mode, budget),
                )
            else:
                protocol = _iteration_protocol(int(budget), safety_limit)
                initial_protocol = _protocol_for_initial(float(safety_limit))
                initial = _load_initial(
                    instance, initial_protocol, cache=initial_cache,
                    cache_key=_initial_key(case_id, mode, "shared"),
                )
            for algorithm in methods:
                for seed in seeds:
                    # The ID is deterministic and independent of trace content;
                    # using a placeholder prevents duplicate resume rows.
                    run_id = f"K|{case_id}|{algorithm}|{seed}|{mode}|{budget}"
                    if run_id in existing:
                        continue
                    result = _record_run(
                        mode=mode, budget=budget, case_id=case_id,
                        row=matrix_row, algorithm_name=algorithm, seed=seed,
                        instance=instance, source_kind=source_kind,
                        source_path=source_path, protocol=protocol,
                        initial=initial,
                    )
                    result["run_id"] = run_id
                    rows.append(result)
                    # JSONL is flushed after every run for interruption-safe
                    # resume.  Rebuilding the potentially large CSV only
                    # every ten rows avoids making diagnostics dominate the
                    # measured search time or the batch wall time.
                    _append_jsonl(output, result)
                    if len(rows) % 10 == 0:
                        _append_jsonl_csv(output, rows)
                    print(json.dumps({
                        "run_id": run_id, "status": result.get("status"),
                        "validation_ok": result.get("validation_ok"),
                        "iterations": result.get("effective_iterations"),
                    }, ensure_ascii=False), flush=True)
    _append_jsonl_csv(output, rows)
    return {
        "planned": len(cases) * len(budgets) * len(methods) * len(seeds),
        "records": len(rows),
        "new_records": len(rows) - len(existing),
        "failed": sum(row.get("status") == "FAILED" for row in rows),
        "invalid": sum(not bool(row.get("validation_ok")) and row.get("status") != "FAILED" for row in rows),
        "output": str(output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("time_budget", "iteration_budget"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--budgets", nargs="*", type=float, default=None)
    parser.add_argument(
        "--methods", nargs="*", default=None,
        help="optional subset of frozen algorithm names; useful for resumable parallel batches",
    )
    parser.add_argument("--safety-limit", type=float, default=600.0)
    args = parser.parse_args(argv)
    if args.mode == "time_budget":
        cases = tuple(args.cases or ALL_KIM_CASES)
        budgets = tuple(args.budgets or TIME_BUDGETS)
        methods = tuple(args.methods or TIME_METHODS)
    else:
        cases = tuple(args.cases or ITERATION_DEFAULT_CASES)
        budgets = tuple(int(value) for value in (args.budgets or ITERATION_BUDGETS))
        methods = tuple(args.methods or ITERATION_METHODS)
    allowed = set(TIME_METHODS if args.mode == "time_budget" else ITERATION_METHODS)
    unknown = sorted(set(methods) - allowed)
    if unknown:
        raise SystemExit(f"unknown methods for {args.mode}: {unknown}")
    result = run_batch(
        args.mode, cases, budgets, methods, SEEDS, args.output,
        float(args.safety_limit),
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
