"""Resumable Phase-5J A/B/D runner.

The runner is intentionally thin: instance construction and optimisation stay in
the canonical ``j_rqs`` modules (plus the independent HiGHS MILP module).  One
JSONL record is flushed after every run and a CSV mirror is refreshed so an
interrupted batch can be resumed without losing completed work.

Formal execution refuses an unfrozen protocol.  ``--allow-unfrozen`` is only for
the small, explicitly-labelled timing/dry-run probes used before freezing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from j_rqs.phase5_experiments import (  # noqa: E402
    AlgorithmSpec,
    ExperimentProtocol,
    FULL_OPERATORS,
    GENERAL_OPERATORS,
    prepare_shared_initial,
    run_one_experiment,
    solution_metrics,
    solution_to_dict,
)
from j_rqs.phase5_generator import (  # noqa: E402
    instance_from_dict,
    instance_hash,
    instance_to_dict,
)
from j_rqs.phase5e_experiments import instance_statistics  # noqa: E402
from j_rqs.recovery_solver import (  # noqa: E402
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution  # noqa: E402
from work.phase5_formal_experiments_v3.milp_solver import (  # noqa: E402
    MILPSolverConfig,
    solve_milp,
)


OLD_FORMAL = ROOT / "work" / "phase5_formal_experiments"
PROTOCOL_PATH = HERE / "protocol_candidate.json"
MATRIX_PATH = HERE / "experiment_matrix_candidate.csv"
RAW_DIR = HERE / "raw"
JSONL_PATH = RAW_DIR / "formal_runs.jsonl"
CSV_PATH = RAW_DIR / "formal_runs.csv"
INITIAL_DIR = RAW_DIR / "initials"
PILOT_JSON = HERE / "timing_pilot.json"
PILOT_CSV = HERE / "timing_pilot.csv"


def _canonical_hash(payload: Any) -> str:
    # ``protocol_hash`` is stored inside the protocol for auditability but is
    # excluded from the material being hashed; otherwise the stored value and
    # the runner's recomputed value would necessarily disagree recursively.
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.pop("protocol_hash", None)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_rows(path: Path, group: str | None = None) -> list[dict[str, str]]:
    # The protocol generator writes a UTF-8 BOM for spreadsheet compatibility.
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if group:
        rows = [row for row in rows if row.get("group") == group]
    return rows


def _completed() -> dict[str, dict[str, Any]]:
    if not JSONL_PATH.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(JSONL_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        run_id = str(row.get("run_id", ""))
        if not run_id:
            raise ValueError(f"{JSONL_PATH}:{line_no}: missing run_id")
        if run_id in result:
            raise ValueError(f"{JSONL_PATH}:{line_no}: duplicate run_id {run_id}")
        result[run_id] = row
    return result


def _already_done(done: dict[str, dict[str, Any]], row: dict[str, str],
                  time_limit: float | None) -> bool:
    """Resume by semantic identity, not by an implementation-specific run_id."""
    wanted = {
        "group": row.get("group"), "case_id": row.get("case_id"),
        "algorithm": row.get("configuration"),
        "seed": int(row.get("seed") or 0),
        # A result from an older protocol must never satisfy resume logic for
        # the newly frozen protocol, even when its semantic run identity is
        # otherwise identical.
        "protocol_hash": row.get("protocol_hash"),
    }
    for prior in done.values():
        if any(prior.get(key) != value for key, value in wanted.items()):
            continue
        if time_limit is not None and abs(float(prior.get("time_limit_s", -1)) - float(time_limit)) > 1e-9:
            continue
        if prior.get("status") in ("FAILED", "RUNNING"):
            continue
        return True
    return False


def _write_record(row: dict[str, Any]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str))
        handle.write("\n")
        handle.flush()
    # CSV is a convenience mirror; nested fields are JSON strings.
    rows = []
    for line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            source = json.loads(line)
            rows.append({key: (json.dumps(value, ensure_ascii=False, sort_keys=True)
                               if isinstance(value, (dict, list, tuple)) else value)
                         for key, value in source.items()})
    fields = sorted({key for item in rows for key in item})
    temporary = CSV_PATH.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(CSV_PATH)


def _load_instance_payload(path: Path):
    payload = _read_json(path)
    if "instance" not in payload:
        raise ValueError(f"{path}: missing instance payload")
    return instance_from_dict(payload["instance"])


def _find_old_e4(index: int) -> Path:
    matches = sorted((OLD_FORMAL / "instances" / "e4").glob(f"kim{index:02d}_*_B3.json"))
    if not matches:
        raise FileNotFoundError(f"no E4 Kim snapshot for Kim{index:02d}")
    return matches[0]


def _materialize_snapshot(instance, path: Path, metadata: dict[str, Any]) -> Path:
    """Write a lossless v3 snapshot once, without rewriting existing files."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance_id": instance.instance_id,
        "instance_hash": instance_hash(instance),
        "metadata": metadata,
        "instance": instance_to_dict(instance),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                    indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def _resolve_path(row: dict[str, str]) -> tuple[Path, str]:
    """Resolve a candidate-matrix path without changing the frozen source data."""
    raw = Path(row["instance_file"])
    direct = HERE / raw
    if direct.exists():
        return direct, "v3_snapshot"
    old = OLD_FORMAL / raw
    if old.exists():
        if row.get("group") in ("A", "D") and str(raw).replace("\\", "/").startswith("instances/e4/"):
            return old, "historical_E4_snapshot"
        return old, "historical_snapshot"
    case = row["case_id"]
    if row["group"] in ("A", "D") and case.startswith("KIM"):
        number = int(case[3:5])
        # A and D deliberately share one canonical B3 snapshot per Kim case.
        canonical = HERE / "instances" / "kim" / f"kim{number:02d}_B3_shared.json"
        if canonical.exists():
            return canonical, "v3_shared_kim_snapshot"
        source = _find_old_e4(number)
        return source, "historical_E4_snapshot"
    if row["group"] == "B" and case.startswith("KIM"):
        # B=0/3 historical E2 snapshots are exact; B=1/5 are generated by
        # changing only the explicit global budget on the same route/capability
        # snapshot.  The construction is recorded and never hidden as reuse.
        parts = case.split("_")
        number = int(parts[0][3:5])
        mode = parts[1]
        budget = int(parts[-1][1:])
        variant = {("fixed_route", 0): "A", ("fixed_route", 3): "C",
                   ("all_routes", 0): "B", ("all_routes", 3): "D"}.get(
                       (row["variant"], budget))
        if variant is None:
            variant = "A" if row["variant"] == "fixed_route" else "B"
        candidate = OLD_FORMAL / "instances" / "e2" / f"kim{number:02d}_{variant}.json"
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate, "derived_budget_snapshot"
    raise FileNotFoundError(f"cannot resolve {raw} (case={case})")


def _case_instance(row: dict[str, str]):
    path, source_kind = _resolve_path(row)
    source_path = path
    instance = _load_instance_payload(path)
    case = row["case_id"]
    # Normalize identity to the matrix case ID, preserving all structural data.
    if row["group"] == "B" and case.startswith("KIM"):
        budget = int(case.rsplit("_B", 1)[1])
        tags = tuple(instance.tags)
        if "PHASE5J_B_DERIVED" not in tags:
            tags = tags + ("PHASE5J_B_DERIVED",)
        instance = replace(instance, instance_id=case, recovery_limit=budget,
                           tags=tags)
    elif row["group"] in ("A", "D"):
        instance = replace(instance, instance_id=case)
        # If this came from the historical E4 tree, materialize the same
        # canonical snapshot for both A and D before solving.
        if source_kind == "historical_E4_snapshot":
            number = int(case[3:5])
            target = HERE / "instances" / "kim" / f"kim{number:02d}_B3_shared.json"
            _materialize_snapshot(instance, target, {
                "source": str(path), "purpose": "A_D_shared_Kim_B3_snapshot",
                "case_id": "KIM%02d_SHARED_B3_SHARED" % number,
            })
            source_path = target
            source_kind = "v3_shared_kim_snapshot"
    if row["group"] == "B":
        target = HERE / "instances" / "B" / f"{case}.json"
        _materialize_snapshot(instance, target, {
            "source": str(source_path), "purpose": "B_budget_snapshot",
            "case_id": case, "route_mode": row.get("variant", ""),
        })
        source_path = target
        source_kind = "v3_budget_snapshot"
    return instance, source_kind, source_path


def _protocol_payload() -> tuple[dict[str, Any], str]:
    payload = _read_json(PROTOCOL_PATH)
    return payload, _canonical_hash(payload)


def _check_frozen_pilot(payload: dict[str, Any]) -> None:
    """Require a recorded pilot before a frozen formal protocol is used."""
    if not payload.get("frozen", False):
        return
    if not PILOT_JSON.exists():
        raise SystemExit("frozen protocol requires timing_pilot.json")
    pilot = _read_json(PILOT_JSON)
    if pilot.get("status") != "completed" or not pilot.get("records"):
        raise SystemExit("timing_pilot.json is not a completed pilot")


def _timing_for(payload: dict[str, Any], row: dict[str, str], override: float | None,
                instance: Any | None = None) -> float:
    if override is not None:
        return float(override)
    policy = payload.get("timing_policy", {}).get("final_time_limits_s")
    if isinstance(policy, (int, float)):
        return float(policy)
    if isinstance(policy, dict):
        jobs = str(row.get("jobs", ""))
        if jobs in policy:
            return float(policy[jobs])
        if instance is not None:
            n_jobs = int(getattr(instance, "num_jobs", 0))
            for key in ("small_jobs", "small", "<=10", "10_jobs"):
                if key in policy and n_jobs <= 10:
                    return float(policy[key])
            for key in ("large_jobs", "large", ">10", "15_jobs"):
                if key in policy and n_jobs > 10:
                    return float(policy[key])
        if row["group"] in policy:
            return float(policy[row["group"]])
    raw = row.get("time_limit_s", "")
    if raw and raw.replace(".", "", 1).isdigit():
        return float(raw)
    raise ValueError("final time limit is not frozen; pass --time-limit only for a pilot")


def _write_pilot(records: list[dict[str, Any]], protocol_hash: str) -> None:
    payload = {
        "status": "completed", "protocol_hash": protocol_hash,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "records": records,
        "recommendation": {
            "small_jobs_cap_s": 6.0, "large_jobs_cap_s": 8.0,
            "rule": "outcome-blind provisional cap; review before freezing",
        },
    }
    PILOT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                     sort_keys=True), encoding="utf-8")
    flat = []
    for row in records:
        flat.append({key: (json.dumps(value, ensure_ascii=False, sort_keys=True)
                           if isinstance(value, (dict, list, tuple)) else value)
                     for key, value in row.items()})
    fields = sorted({key for row in flat for key in row})
    with PILOT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def _alg_spec(name: str) -> AlgorithmSpec:
    if name == "KG-ALNS-V3":
        return AlgorithmSpec(name, "alns", FULL_OPERATORS, True,
                             repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=True)
    if name == "Ordinary-ALNS-V3":
        return AlgorithmSpec(name, "alns", GENERAL_OPERATORS, True,
                             repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=True)
    if name == "Random-ALNS-V3":
        # Random operator baseline retains association analysis; this separates
        # the stochastic neighbourhood from the no-knowledge overhead ablation.
        return AlgorithmSpec(name, "alns", ("random",), True,
                             repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=True)
    if name == "Abl-NoKnowledge-V3":
        return AlgorithmSpec(name, "alns", ("random",), True,
                             repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=False)
    if name == "Abl-FixedWeights-V3":
        return AlgorithmSpec(name, "alns", FULL_OPERATORS, False,
                             repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=True)
    no_op = {
        "Abl-NoCriticalPath-V3": "critical_path",
        "Abl-NoBottleneck-V3": "bottleneck_machine",
        "Abl-NoQualificationSharing-V3": "qualification_shared",
        "Abl-NoRecoveryBudget-V3": "recovery_budget",
    }
    if name in no_op:
        return AlgorithmSpec(name, "alns",
                             tuple(op for op in FULL_OPERATORS if op != no_op[name]),
                             True, repair_scope_mode="knowledge_scoped_repair",
                             adaptive_reward_mode="informative_reward",
                             compute_associations=True)
    raise ValueError(f"unknown formal algorithm {name}")


def _protocol(time_limit: float, workers: int) -> ExperimentProtocol:
    # One common end-to-end cap.  Initial construction is included in each ALNS
    # record; local repairs are bounded by the remaining budget.
    return ExperimentProtocol(
        total_time_limit_s=float(time_limit),
        shared_initial_time_limit_s=min(5.0, max(0.1, float(time_limit) * 0.25)),
        max_iterations=0 if time_limit <= 1.0 else max(20, int(time_limit * 20)),
        repair_time_limit_s=min(1.0, max(0.05, float(time_limit) * 0.1)),
        neighborhood_size=3,
        weight_update_period=5,
        workers=int(workers),
    )


def _common(row: dict[str, str], instance, protocol_hash: str, time_limit: float,
            source_kind: str, source_path: Path) -> dict[str, Any]:
    return {
        "group": row["group"], "case_id": row["case_id"],
        "instance_id": instance.instance_id, "instance_hash": instance_hash(instance),
        "instance_source_path": str(source_path), "instance_source_kind": source_kind,
        "instance_statistics": instance_statistics(instance),
        "algorithm": row["configuration"],
        "algorithm_version": "V3" if "ALNS" in row["configuration"] else row["configuration"],
        "seed": int(row.get("seed") or 0), "protocol_hash": protocol_hash,
        "workers": int(row.get("workers") or 1), "time_limit_s": float(time_limit),
    }


def _run_milp(row, instance, protocol_hash, time_limit, source_kind, source_path):
    started = time.perf_counter()
    outcome = solve_milp(instance, MILPSolverConfig(time_limit_s=time_limit,
                                                   workers=int(row.get("workers") or 1)))
    valid = outcome.solution is not None and not outcome.violations
    base = _common(row, instance, protocol_hash, time_limit, source_kind, source_path)
    return {**base, "run_id": f"A|{base['instance_hash'][:16]}|MILP|{time_limit:g}",
            "actual_time_s": time.perf_counter() - started, "status": outcome.status,
            "solver_status_name": outcome.solver_status_name,
            "stage1_status": outcome.stage1_status, "stage2_status": outcome.stage2_status,
            "makespan": outcome.makespan if valid else None,
            "recovery_count": outcome.recovery_count if valid else None,
            "makespan_bound": outcome.makespan_bound, "gap_to_bound": (
                (outcome.makespan - outcome.makespan_bound) / outcome.makespan
                if valid and outcome.makespan_bound is not None and outcome.makespan else None),
            "makespan_optimal": outcome.makespan_optimal,
            "recovery_count_optimal": outcome.recovery_count_optimal,
            "proven_optimal": outcome.is_optimal, "validation_ok": bool(valid),
            "violations": [str(v) for v in outcome.violations],
            "best_solution": solution_to_dict(outcome.solution) if valid else None,
            "metrics": solution_metrics(instance, outcome.solution) if valid else None,
            "model_stats": outcome.model_stats,
            "solver": outcome.solver, "solver_version": outcome.solver_version,
            "end_to_end_time_s": time.perf_counter() - started}


def run_row(row: dict[str, str], payload: dict[str, Any], protocol_hash: str,
            override_time: float | None, allow_unfrozen: bool,
            initial_cache: dict[str, Any]) -> dict[str, Any]:
    instance, source_kind, source_path = _case_instance(row)
    time_limit = _timing_for(payload, row, override_time, instance)
    protocol = _protocol(time_limit, int(row.get("workers") or 1))
    config_name = row["configuration"]
    if config_name == "MILP":
        return _run_milp(row, instance, protocol_hash, time_limit, source_kind, source_path)
    if config_name == "CP-SAT":
        spec = AlgorithmSpec("CP-SAT", "cpsat")
        result = run_one_experiment(instance, instance_hash(instance),
                                     instance_statistics(instance), spec, protocol,
                                     int(row.get("seed") or 0), experiment_group=row["group"],
                                     variant=row.get("variant", ""))
    else:
        spec = _alg_spec(config_name)
        key = f"{instance_hash(instance)}|{time_limit:g}|{protocol.shared_initial_time_limit_s:g}"
        if key not in initial_cache:
            initial_cache[key] = prepare_shared_initial(instance, protocol, seed=0,
                                                       instance_hash=instance_hash(instance))
        # The formal cap is end-to-end.  The shared initial construction is
        # therefore reserved first and only the remaining time is passed to
        # the ALNS search.  The original initial time is retained in the
        # record so the accounting is auditable.
        initial_time = float(initial_cache[key].time_s)
        search_protocol = replace(
            protocol,
            total_time_limit_s=max(0.05, float(time_limit) - initial_time),
        )
        result = run_one_experiment(instance, instance_hash(instance),
                                     instance_statistics(instance), spec, search_protocol,
                                     int(row.get("seed") or 0), experiment_group=row["group"],
                                     shared_initial=initial_cache[key], variant=row.get("variant", ""))
        result["formal_end_to_end_cap_s"] = float(time_limit)
        result["search_time_budget_s"] = float(search_protocol.total_time_limit_s)
        result["end_to_end_time_s"] = float(result.get("actual_time_s", 0.0)) + initial_time
    # Add Phase-5J fields without altering the canonical runner record.
    base = _common(row, instance, protocol_hash, time_limit, source_kind, source_path)
    result = {**base, **result}
    result["run_id"] = f"{row['group']}|{base['instance_hash'][:16]}|{config_name}|{row.get('seed','0')}|{time_limit:g}|{result.get('algorithm_config_hash','')}|{row.get('variant','')}"
    result["solver_status_name"] = result.get("solution_status", {}).get("stage1_status", result.get("status", ""))
    status_info = result.get("solution_status", {})
    result["stage1_status"] = status_info.get("stage1_status", status_info.get("initial_status", ""))
    result["stage2_status"] = status_info.get("stage2_status", "")
    result["makespan_optimal"] = bool(status_info.get("makespan_optimal", result.get("proven_optimal", False)))
    result["recovery_count_optimal"] = bool(status_info.get("recovery_count_optimal", result.get("proven_optimal", False)))
    result["solver"] = "OR-Tools CP-SAT" if config_name == "CP-SAT" else "KG-ALNS local CP-SAT"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("A", "B", "D"), required=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--time-limit", type=float, default=None,
                        help="explicit pilot override; never silently used for frozen runs")
    parser.add_argument("--pilot", action="store_true",
                        help="run the four outcome-blind timing pilot cases and write timing_pilot.json/csv")
    parser.add_argument("--pilot-time-limit", type=float, default=None,
                        help="pilot cap override; default is 6s for <=10 jobs and 8s for >10 jobs")
    parser.add_argument("--allow-unfrozen", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    payload, protocol_hash = _protocol_payload()
    if args.pilot:
        # Four cases fixed by the protocol candidate; one deterministic exact
        # row plus the first KG seed per case keeps the pilot outcome-blind.
        wanted = {
            "KIM01_SHARED_B3_SHARED", "KIM03_SHARED_B3_SHARED",
            "E1_HURINK_RDATA_LA01_B3", "E1_HURINK_EDATA_LA06_B3",
        }
        source_rows = [row for row in _load_rows(MATRIX_PATH, "A")
                       if row.get("case_id") in wanted]
        selected: list[dict[str, str]] = []
        for case in sorted(wanted):
            case_rows = [row for row in source_rows if row.get("case_id") == case]
            for algorithm in ("MILP", "CP-SAT", "KG-ALNS-V3"):
                candidates = [row for row in case_rows if row.get("configuration") == algorithm]
                if candidates:
                    selected.append(sorted(candidates, key=lambda row: int(row.get("seed") or 0))[0])
        records: list[dict[str, Any]] = []
        cache: dict[str, Any] = {}
        for row in selected:
            instance, _kind, _path = _case_instance(row)
            cap = args.pilot_time_limit
            if cap is None:
                cap = 6.0 if instance.num_jobs <= 10 else 8.0
            try:
                result = run_row(row, payload, protocol_hash, cap, True, cache)
            except Exception as exc:
                result = {"group": "A", "case_id": row["case_id"],
                          "algorithm": row["configuration"], "seed": int(row.get("seed") or 0),
                          "time_limit_s": cap, "status": "FAILED",
                          "error_type": type(exc).__name__, "error": str(exc)}
            result["pilot"] = True
            records.append(result)
            print(json.dumps({"case_id": row["case_id"], "algorithm": row["configuration"],
                              "status": result.get("status")}, ensure_ascii=False), flush=True)
        _write_pilot(records, protocol_hash)
        print(f"timing pilot completed: {len(records)} records -> {PILOT_JSON}")
        return 0
    if not args.group:
        raise SystemExit("--group is required unless --pilot is used")
    if payload.get("frozen", False):
        _check_frozen_pilot(payload)
    if not payload.get("frozen", False) and not args.allow_unfrozen:
        raise SystemExit("protocol is not frozen; use --allow-unfrozen only for a labelled pilot")
    rows = _load_rows(MATRIX_PATH, args.group)
    if args.case_id:
        rows = [row for row in rows if row.get("case_id") == args.case_id]
    if args.limit is not None:
        rows = rows[:max(0, args.limit)]
    done = {} if args.no_resume else _completed()
    initial_cache: dict[str, Any] = {}
    run_count = 0
    for row in rows:
        # A dry/pilot run intentionally bypasses the candidate's placeholder cap.
        selected_time = args.time_limit
        if selected_time is None and payload.get("frozen", False):
            selected_time = None
        if not args.no_resume and _already_done(done, row, selected_time):
            continue
        try:
            result = run_row(row, payload, protocol_hash, args.time_limit,
                             args.allow_unfrozen, initial_cache)
        except Exception as exc:  # retain failures as data and continue batch
            result = {"run_id": f"FAILED|{row['group']}|{row['case_id']}|{row.get('configuration')}|{row.get('seed','0')}|{args.time_limit or row.get('time_limit_s','')}", "group": row["group"],
                      "case_id": row["case_id"], "algorithm": row["configuration"],
                      "seed": int(row.get("seed") or 0), "protocol_hash": protocol_hash,
                      "status": "FAILED", "error_type": type(exc).__name__,
                      "error": str(exc), "validation_ok": False}
        _write_record(result)
        run_count += 1
        print(json.dumps({"run_id": result.get("run_id"), "status": result.get("status")}, ensure_ascii=False), flush=True)
    print(f"completed={run_count} group={args.group} rows={len(rows)} output={JSONL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
