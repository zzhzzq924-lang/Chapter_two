"""Acceptance-only Random-ALNS rerun for the two non-overlap pilot states."""
from __future__ import annotations
import csv, hashlib, json, time
from pathlib import Path
from .kg_alns import KGALNSConfig, run_kg_alns
from .phase5_experiments import solution_from_dict
from .phase5_generator import instance_hash, load_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

INPUT = Path("work/phase6_medium_benchmark_v1")
PILOT = Path("work/job_nooverlap_v2_pilot_v1")
OUT = Path("work/job_nooverlap_v2_acceptance_v1")
CASES = (("KG_MED_M01", 101), ("KG_MED_M02", 104))

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    saved = json.loads((PILOT / "solutions.json").read_text(encoding="utf-8"))
    rows = []
    for instance_id, seed in CASES:
        ip = INPUT / "instances" / f"{instance_id}.json"
        bundle = load_instance(ip)
        instance = bundle.instance
        initial = solution_from_dict(saved[f"{instance_id}|{seed}|initial"])
        initial_issues = validate_recovery_solution(instance, initial)
        if initial_issues:
            raise RuntimeError(f"initial solution invalid: {instance_id}/{seed}: {initial_issues}")
        cfg = KGALNSConfig(
            seed=seed, total_time_limit_s=20.0, max_iterations=10000,
            initial_time_limit_s=1.0, repair_time_limit_s=2.0,
            adaptive_weights=True, weight_update_period=5,
            reaction_factor=0.3, exploration_probability=0.05,
            initial_temperature_cmax=10.0, initial_temperature_recovery=1.0,
            cooling_rate=0.97, stagnation_threshold=10, accept_equal=True,
            local_timing_mode="global_resequence", repair_scope_mode="global_resequence",
            adaptive_reward_mode="informative_reward",
            enabled_operators=("random",), compute_associations=False,
        )
        started = time.perf_counter()
        result = run_kg_alns(instance, cfg, initial_solution=initial)
        elapsed = time.perf_counter() - started
        solution = result.best_solution
        issues = validate_recovery_solution(instance, solution) if solution else ("missing solution",)
        metrics = recompute_recovery_metrics(instance, solution) if solution else (None, None)
        rows.append({
            "instance_id": instance_id, "seed": seed, "algorithm": "Random-ALNS",
            "status": result.status, "solver_time_s": elapsed,
            "iterations": result.iterations, "best_updates": sum(bool(e.get("best_updated")) for e in result.trace),
            "cmax": metrics[0] if not issues else None,
            "recovery_count": metrics[1] if not issues else None,
            "validation_ok": not bool(issues),
            "budget_ok": bool(not issues and metrics[1] <= instance.recovery_limit),
            "violations": json.dumps([str(x) for x in issues], ensure_ascii=False),
            "initial_solution_sha256": hashlib.sha256(json.dumps(saved[f"{instance_id}|{seed}|initial"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "instance_file_sha256": sha256(ip), "instance_hash": instance_hash(instance),
            "candidate_total": sum(1 for e in result.trace),
        })
        (OUT / f"{instance_id}_seed{seed}_trace.json").write_text(json.dumps(list(result.trace), ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "random_acceptance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for row in rows for k in row}))
        writer.writeheader(); writer.writerows(rows)
    (OUT / "validation_report.json").write_text(json.dumps({"rows": rows, "all_valid": all(r["validation_ok"] and r["budget_ok"] for r in rows)}, indent=2), encoding="utf-8")
    (OUT / "protocol.json").write_text(json.dumps({"algorithm": "Random-ALNS", "cases": CASES, "time_limit_s": 20.0, "repair_time_limit_s": 2.0, "workers": 1, "source_initial_solutions": str(PILOT / "solutions.json")}, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
