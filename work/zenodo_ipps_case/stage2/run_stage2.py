"""Stage-2 Zenodo case study runner.

This driver only orchestrates the existing solver and KG-ALNS implementation;
it does not alter operators, masks, constraints, or objectives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import RecoveryInstance, RecoverySolution
from j_rqs.recovery_solver import RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution


ROOT = Path(__file__).parents[1]
DATA = ROOT / "data"
OUT = ROOT / "stage2"
INSTANCE_PATH = DATA / "case_instance.json"
GRAPH_PATH = DATA / "knowledge_graph.json"
SEEDS = (101, 102, 103, 104, 105)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid(instance: RecoveryInstance, solution: RecoverySolution | None) -> tuple[bool, list[str]]:
    if solution is None:
        return False, ["solution_missing"]
    issues = validate_recovery_solution(instance, solution)
    return not issues, [f"{x.code}: {x.detail}" for x in issues]


def solve_initial(instance: RecoveryInstance, seed: int) -> tuple[RecoverySolution | None, float, str]:
    started = time.perf_counter()
    out = solve_recovery_instance(instance, RecoverySolverConfig(time_limit_s=20.0, workers=1, random_seed=seed))
    return out.solution, time.perf_counter() - started, out.status


def config(seed: int, budget: int, total: float) -> KGALNSConfig:
    return KGALNSConfig(
        total_time_limit_s=total, repair_time_limit_s=2.0, max_iterations=10000,
        initial_time_limit_s=1.0,
        seed=seed, adaptive_weights=True, weight_update_period=5,
        reaction_factor=0.3, exploration_probability=0.05, cooling_rate=0.97,
        initial_temperature_cmax=10.0, initial_temperature_recovery=1.0,
        local_timing_mode="global_resequence", repair_scope_mode="global_resequence",
        adaptive_reward_mode="informative_reward", kg_joint_route_policy="alternate",
        kg_joint_selection_mode="value_ranked", diversity_control_enabled=True,
        enabled_operators=("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint"),
        compute_associations=True,
    )


def run_one(instance: RecoveryInstance, graph: ProcessKnowledgeGraph, seed: int, initial: RecoverySolution | None, budget: int, total: float) -> dict:
    started = time.perf_counter()
    if initial is None:
        initial, init_time, init_status = solve_initial(instance, seed)
    else:
        init_time, init_status = 0.0, "REUSED"
    initial_ok, initial_issues = valid(instance, initial)
    if not initial_ok:
        return {"seed": seed, "budget": budget, "status": "NO_INITIAL", "initial_status": init_status, "initial_issues": initial_issues, "initial_time_s": init_time}
    result = run_kg_alns(instance, config(seed, budget, total), initial_solution=initial, graph=graph)
    best_ok, best_issues = valid(instance, result.best_solution)
    metrics = recompute_recovery_metrics(instance, result.best_solution) if result.best_solution else None
    payload = {
        "seed": seed, "budget": budget, "status": result.status,
        "initial_status": result.initial_status, "initial_time_s": init_time,
        "initial_solution": solution_to_dict(initial),
        "initial_validation_ok": initial_ok, "initial_validation_issues": initial_issues,
        "final_validation_ok": best_ok, "final_validation_issues": best_issues,
        "final_solution": solution_to_dict(result.best_solution) if result.best_solution else None,
        "initial_cmax": initial.reported_makespan, "initial_recovery_count": len(initial.recovered),
        "final_cmax": metrics[0] if metrics else None, "final_recovery_count": metrics[1] if metrics else None,
        "iterations": result.iterations, "total_time_s": result.total_time_s,
        "trace": list(result.trace), "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats, "final_weights": result.final_weights,
        "termination_reason": result.termination_reason,
        "run_elapsed_s": time.perf_counter() - started,
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("feasibility", "formal", "budget0", "budget1", "budget2"), default="feasibility")
    ap.add_argument("--time-limit", type=float, default=180.0)
    ap.add_argument("--seeds", default="101,102,103,104,105")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_instance(INSTANCE_PATH)
    base = bundle.instance
    graph = ProcessKnowledgeGraph.load_json(GRAPH_PATH)
    protocol = {"instance_path": str(INSTANCE_PATH), "instance_sha256": sha256(INSTANCE_PATH), "graph_sha256": sha256(GRAPH_PATH), "instance_hash": instance_hash(base), "mode": args.mode, "time_limit_s": args.time_limit, "seeds": [int(x) for x in args.seeds.split(",")], "workers": 1, "repair_time_limit_s": 2.0, "algorithm": "KG-ALNS B2", "solver_called_by_this_driver": args.mode != "feasibility"}
    (OUT / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.mode == "feasibility":
        rows = []
        for seed in [int(x) for x in args.seeds.split(",")]:
            solution, elapsed, status = solve_initial(base, seed)
            ok, issues = valid(base, solution)
            rows.append({"seed": seed, "status": status, "elapsed_s": elapsed, "validation_ok": ok, "issues": issues, "solution": solution_to_dict(solution) if solution else None})
        (OUT / "feasibility_report.json").write_text(json.dumps({"protocol": protocol, "runs": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"mode": args.mode, "runs": len(rows), "valid": sum(r["validation_ok"] for r in rows)}))
        return
    rows = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        inst = base if args.mode == "formal" else replace(base, recovery_limit=int(args.mode[-1]))
        initial, _, _ = solve_initial(inst, seed)
        rows.append(run_one(inst, graph, seed, initial, inst.recovery_limit, args.time_limit))
        with (OUT / ("formal_runs.jsonl" if args.mode == "formal" else f"{args.mode}_runs.jsonl")).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
    print(json.dumps({"mode": args.mode, "runs": len(rows), "valid": sum(r.get("final_validation_ok", False) for r in rows)}))


if __name__ == "__main__":
    main()
