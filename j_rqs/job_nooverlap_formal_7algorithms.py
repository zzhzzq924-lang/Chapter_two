"""Formal seven-algorithm experiment under the workpiece non-overlap model.

This driver never reads historical result rows as experimental observations. It
generates new validated initial solutions, then executes the four optimizers
and the three deterministic CDR constructors with atomic, resumable records.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys, tempfile, time
from pathlib import Path
from typing import Any

from .cdr_scheduler import construct_cdr
from .ga_scheduler import GAConfig, run_ga
from .kg_alns import KGALNSConfig, run_kg_alns
from .metaheuristic_decoder import signature
from .phase5_experiments import solution_from_dict, solution_to_dict
from .phase5_generator import instance_hash, load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from .recovery_model import RecoverySolution
from .vns_scheduler import run_vns

INPUT = Path("work/phase6_medium_benchmark_v1")
INSTANCES = tuple(f"KG_MED_M0{i}" for i in range(1, 9))
SEEDS = (101, 102, 103, 104, 105)
OPTIMIZERS = ("CP-SAT", "GA", "VNS", "KG-ALNS-B2")
CDR = ("CDR2", "CDR3", "CDR4")

def sha256(path: Path) -> str:
    h = hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()

def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)

def key(instance_id: str, seed: int | None, algorithm: str) -> str:
    if algorithm in CDR:
        return f"{instance_id}|deterministic|{algorithm}"
    return f"{instance_id}|seed{seed}|{algorithm}"

def solution_from_signature(row: dict[str, Any]) -> RecoverySolution | None:
    sig = row.get("signature")
    if not sig or len(sig) != 4:
        return None
    routes = {int(k): v for k, v in sig[0]}
    assignment = {tuple(k): int(v) for k, v in sig[1]}
    starts = {tuple(k): int(v) for k, v in sig[2]}
    recovered = frozenset(tuple(x) for x in sig[3])
    return RecoverySolution(routes, recovered, assignment, starts,
                            int(row["cmax"]), int(row["recovery_count"]),
                            "formal_record_reconstruction")

def load_and_normalize_rows(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "runs.jsonl"
    if not path.exists():
        return {}
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cdr_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    kept: dict[str, dict[str, Any]] = {}
    for row in raw:
        if row.get("algorithm") in CDR:
            cdr_groups.setdefault((row["instance_id"], row["algorithm"]), []).append(row)
        else:
            kept[row["run_id"]] = row
    duplicates = {f"{i}|{a}": [r["run_id"] for r in rs] for (i, a), rs in cdr_groups.items() if len(rs) > 1}
    if duplicates:
        backup = root / "runs_pre_cdr_dedupe.jsonl"
        if not backup.exists():
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        manifest = {"duplicates": duplicates, "policy": "retain first validated deterministic row per instance/operator", "backup": backup.name}
        atomic_json(root / "cdr_dedupe_manifest.json", manifest)
    for (instance_id, algorithm), rows in cdr_groups.items():
        row = dict(rows[0]); row["run_id"] = key(instance_id, None, algorithm); row["seed"] = None; row["deterministic"] = True
        kept[row["run_id"]] = row
    if duplicates:
        ordered = sorted(kept.values(), key=lambda r: r["run_id"])
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8")
    return kept

def ensure_solution_artifacts(root: Path, rows: dict[str, dict[str, Any]]) -> None:
    sol_dir = root / "solutions"; sol_dir.mkdir(parents=True, exist_ok=True)
    for run_id, row in rows.items():
        target = sol_dir / f"{run_id.replace('|', '_')}.json"
        if target.exists() or row.get("algorithm") in CDR and row.get("signature") is None:
            continue
        sol = solution_from_signature(row)
        if sol is not None:
            atomic_json(target, {"run_id": run_id, "source": "reconstructed_from_record_signature", "solution": solution_to_dict(sol)})

def validate(instance, solution):
    issues = validate_recovery_solution(instance, solution) if solution else ("MISSING_SOLUTION",)
    metrics = recompute_recovery_metrics(instance, solution) if solution and not issues else (None, None)
    budget_ok = bool(metrics[1] is not None and metrics[1] <= instance.recovery_limit)
    return issues, metrics, budget_ok

def config_payload(cfg) -> dict[str, Any]:
    return dict(cfg.__dict__) if hasattr(cfg, "__dict__") else {}

def run_optimizer(instance, graph, initial, algorithm, seed):
    if algorithm == "CP-SAT":
        started = time.perf_counter()
        out = solve_recovery_instance(
            instance, RecoverySolverConfig(time_limit_s=180.0, workers=1, random_seed=seed),
            RecoveryScenario(hint_solution=initial),
        )
        return out.solution, {
            "status": out.status, "search_time_s": time.perf_counter() - started,
            "solver_status": out.status, "stage1_status": out.stage1_status,
            "stage2_status": out.stage2_status,
            "makespan_optimal": out.makespan_optimal,
            "recovery_count_optimal": out.recovery_count_optimal,
            "makespan_bound": out.makespan_bound,
            "recovery_count_bound": out.recovery_count_bound,
            "trace": [], "config": {"time_limit_s": 180.0, "workers": 1, "random_seed": seed, "hint_solution": True},
        }
    common = dict(
        seed=seed, total_time_limit_s=180.0, max_iterations=10000,
        initial_time_limit_s=1.0, repair_time_limit_s=2.0,
        adaptive_weights=True, weight_update_period=5, reaction_factor=0.3,
        exploration_probability=0.05, initial_temperature_cmax=10.0,
        initial_temperature_recovery=1.0, cooling_rate=0.97,
        stagnation_threshold=10, accept_equal=True,
        local_timing_mode="global_resequence", repair_scope_mode="global_resequence",
        adaptive_reward_mode="informative_reward",
    )
    if algorithm == "GA":
        started = time.perf_counter(); out = run_ga(instance, initial, GAConfig(time_limit_s=180.0, seed=seed))
        return out["solution"], {**out, "search_time_s": time.perf_counter() - started, "config": out.get("config", {})}
    if algorithm == "VNS":
        started = time.perf_counter(); out = run_vns(instance, initial, time_limit_s=180.0, seed=seed, max_candidates=20)
        return out["solution"], {**out, "search_time_s": time.perf_counter() - started}
    cfg = KGALNSConfig(
        **common,
        enabled_operators=("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint"),
        compute_associations=True, kg_joint_route_policy="alternate",
        kg_joint_selection_mode="value_ranked", diversity_control_enabled=True,
    )
    started = time.perf_counter(); out = run_kg_alns(instance, cfg, initial_solution=initial, graph=graph)
    return out.best_solution, {
        "status": out.status, "search_time_s": time.perf_counter() - started,
        "iterations": out.iterations, "trace": list(out.trace),
        "weight_history": list(out.weight_history), "operator_stats": out.operator_stats,
        "final_weights": out.final_weights, "termination_reason": out.termination_reason,
        "config": config_payload(cfg),
    }

def make_row(instance_id, seed, algorithm, initial_meta, solution, details):
    instance = initial_meta["instance"]
    issues, metrics, budget_ok = validate(instance, solution)
    trace = details.get("trace", [])
    row = {
        "run_id": key(instance_id, seed, algorithm), "instance_id": instance_id,
        "seed": seed, "algorithm": algorithm,
        "status": details.get("status", "FEASIBLE" if solution else "NO_SOLUTION"),
        "cmax": metrics[0], "recovery_count": metrics[1],
        "initial_cmax": initial_meta["cmax"], "initial_recovery_count": initial_meta["recovery_count"],
        "initial_generation_time_s": initial_meta["generation_time_s"],
        "search_time_s": details.get("search_time_s"),
        "total_computation_time_s": initial_meta["generation_time_s"] + (details.get("search_time_s") or 0.0),
        "iterations": details.get("iterations"), "validation_ok": not bool(issues),
        "budget_ok": budget_ok, "violations": [str(x) for x in issues],
        "instance_hash": initial_meta["instance_hash"],
        "instance_file_sha256": initial_meta["instance_file_sha256"],
        "graph_file_sha256": initial_meta["graph_file_sha256"],
        "initial_solution_sha256": initial_meta["solution_sha256"],
        "candidate_count": details.get("candidate_total"),
        "feasible_candidates": details.get("feasible_candidates", details.get("feasible_offspring")),
        "best_updates": details.get("best_updates"),
        "signature": list(signature(solution)) if solution and not issues else None,
    }
    if algorithm == "CP-SAT":
        for field in ("solver_status", "stage1_status", "stage2_status", "makespan_optimal", "recovery_count_optimal", "makespan_bound", "recovery_count_bound"):
            row[field] = details.get(field)
    return row

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", default="work/job_nooverlap_v2_formal_7algorithms"); parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args(); root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    rows_path = root / "runs.jsonl"; initial_dir = root / "initial_solutions"; trace_dir = root / "traces"; initial_dir.mkdir(exist_ok=True); trace_dir.mkdir(exist_ok=True)
    existing = load_and_normalize_rows(root)
    ensure_solution_artifacts(root, existing)
    protocol = {"schema": "JOB_NONOVERLAP_FORMAL_7ALG/1", "git_head": "5bd34d6b2dc25543a9cd0a50fac426c76b2e96fb", "python": sys.version, "platform": platform.platform(), "instances": INSTANCES, "seeds": SEEDS, "algorithms": [*CDR, *OPTIMIZERS], "initial_time_limit_s": 20.0, "formal_time_limit_s": 180.0, "repair_time_limit_s": 2.0, "workers": 1}
    atomic_json(root / "experiment_protocol.json", protocol)
    initial_cache = {}
    for instance_id in INSTANCES:
        ip = INPUT / "instances" / f"{instance_id}.json"; gp = INPUT / "graphs" / f"{instance_id}.json"
        bundle = load_instance(ip); instance = bundle.instance; graph = ProcessKnowledgeGraph.load_json(gp)
        for seed in SEEDS:
            ikey = f"{instance_id}|seed{seed}"
            sp = initial_dir / f"{instance_id}_seed{seed}.json"
            if sp.exists():
                payload = json.loads(sp.read_text(encoding="utf-8")); initial = solution_from_dict(payload["solution"]); gen_time = payload["generation_time_s"]
            else:
                started = time.perf_counter(); out = solve_recovery_instance(instance, RecoverySolverConfig(time_limit_s=20.0, workers=1, random_seed=seed)); gen_time = time.perf_counter() - started; initial = out.solution
                if initial is None or validate_recovery_solution(instance, initial):
                    raise RuntimeError(f"NO_VALID_INITIAL {instance_id}/seed{seed}")
                atomic_json(sp, {"instance_id": instance_id, "seed": seed, "generation_time_s": gen_time, "solution": solution_to_dict(initial), "validation_ok": True})
            issues, metrics, budget_ok = validate(instance, initial)
            if issues or not budget_ok: raise RuntimeError(f"INVALID_INITIAL {instance_id}/seed{seed}: {issues}")
            initial_meta = {"instance": instance, "cmax": metrics[0], "recovery_count": metrics[1], "generation_time_s": gen_time, "solution_sha256": hashlib.sha256(json.dumps(solution_to_dict(initial), sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "instance_hash": instance_hash(instance), "instance_file_sha256": sha256(ip), "graph_file_sha256": sha256(gp)}
            initial_cache[ikey] = (initial, graph, initial_meta)
    if args.initial_only:
        print(json.dumps({"initial_solutions": len(initial_cache)}, ensure_ascii=False)); return
    # CDR2/3/4 are deterministic: one run per instance, independent of seed.
    for instance_id in INSTANCES:
        initial, graph, meta = initial_cache[f"{instance_id}|seed{SEEDS[0]}"]
        for algorithm in CDR:
            run_id = key(instance_id, None, algorithm)
            if run_id in existing: continue
            started = time.perf_counter(); out = construct_cdr(meta["instance"], algorithm)
            solution = out.solution
            details = {"status": out.status, "search_time_s": time.perf_counter() - started, "backtracks": out.backtracks}
            row = make_row(instance_id, None, algorithm, meta, solution, details); row["run_id"] = run_id; row["seed"] = None; row["deterministic"] = True
            with rows_path.open("a", encoding="utf-8") as handle: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            atomic_json(root / "traces" / f"{run_id.replace('|', '_')}.json", {"algorithm": algorithm, "trace": [], "weight_history": [], "operator_stats": {}, "final_weights": {}})
            atomic_json(root / "solutions" / f"{run_id.replace('|', '_')}.json", {"run_id": run_id, "source": "fresh_deterministic_run", "solution": solution_to_dict(solution) if solution else None})
            existing[run_id] = row
    for cache_key, (initial, graph, meta) in initial_cache.items():
        instance_id, seed_text = cache_key.split("|seed", 1)
        seed = int(seed_text)
        for algorithm in OPTIMIZERS:
            run_id = key(instance_id, seed, algorithm)
            if run_id in existing: continue
            started = time.perf_counter()
            if algorithm in CDR:
                out = construct_cdr(meta["instance"], algorithm); solution = out.solution; details = {"status": out.status, "search_time_s": time.perf_counter() - started, "backtracks": out.backtracks}
            else:
                solution, details = run_optimizer(meta["instance"], graph, initial, algorithm, seed)
            row = make_row(instance_id, seed, algorithm, meta, solution, details)
            with rows_path.open("a", encoding="utf-8") as handle: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            atomic_json(trace_dir / f"{run_id.replace('|', '_')}.json", {"algorithm": algorithm, "trace": details.get("trace", []), "weight_history": details.get("weight_history", []), "operator_stats": details.get("operator_stats", {}), "final_weights": details.get("final_weights", {})})
            atomic_json(root / "solutions" / f"{run_id.replace('|', '_')}.json", {"run_id": run_id, "source": "fresh_formal_run", "solution": solution_to_dict(solution) if solution else None})
            existing[run_id] = row
    print(json.dumps({"records": len(existing), "output": str(root)}, ensure_ascii=False))

if __name__ == "__main__": main()
