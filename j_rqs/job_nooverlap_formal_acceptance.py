"""Post-run acceptance gate for the 184-record formal experiment."""
from __future__ import annotations
import argparse, hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path

from .phase5_experiments import solution_from_dict
from .phase5_generator import load_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

INSTANCES = tuple(f"KG_MED_M0{i}" for i in range(1, 9))
SEEDS = (101, 102, 103, 104, 105)
CDR = ("CDR2", "CDR3", "CDR4")
OPTIMIZERS = ("CP-SAT", "GA", "VNS", "KG-ALNS-B2")
EXPECTED_COUNTS = {"CDR2": 8, "CDR3": 8, "CDR4": 8, "CP-SAT": 40, "GA": 40, "VNS": 40, "KG-ALNS-B2": 40}

def sha256(path: Path) -> str:
    h = hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()

def expected_ids():
    ids = {f"{i}|deterministic|{a}" for i in INSTANCES for a in CDR}
    ids.update(f"{i}|seed{s}|{a}" for i in INSTANCES for s in SEEDS for a in OPTIMIZERS)
    return ids

def git_head(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None

def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", default="work/job_nooverlap_v2_formal_7algorithms_v1"); parser.add_argument("--project-root", default=".")
    args = parser.parse_args(); root = Path(args.project_root).resolve(); out = (root / args.output).resolve()
    runs_path = out / "runs.jsonl"; problems = []; rows = []
    if not runs_path.exists():
        problems.append("runs.jsonl missing")
    else:
        rows = [json.loads(x) for x in runs_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [r.get("run_id") for r in rows]; duplicates = sorted({x for x in ids if ids.count(x) > 1})
    expected = expected_ids(); actual = set(ids)
    if duplicates: problems.append({"duplicate_task_keys": duplicates})
    if actual - expected: problems.append({"unexpected_task_keys": sorted(actual - expected)})
    if expected - actual: problems.append({"missing_task_keys": sorted(expected - actual)})
    counts = {a: sum(r.get("algorithm") == a for r in rows) for a in EXPECTED_COUNTS}
    for alg, expected_count in EXPECTED_COUNTS.items():
        if counts[alg] != expected_count: problems.append(f"{alg}: {counts[alg]}/{expected_count} records")
    input_root = root / "work" / "phase6_medium_benchmark_v1"; sol_dir = out / "solutions"; trace_dir = out / "traces"
    validated = 0
    for row in rows:
        run_id = row.get("run_id", "")
        if not row.get("validation_ok") or not row.get("budget_ok") or row.get("violations") not in ([], None):
            problems.append({"row_not_valid": run_id, "validation_ok": row.get("validation_ok"), "budget_ok": row.get("budget_ok"), "violations": row.get("violations")})
            continue
        sol_path = sol_dir / f"{run_id.replace('|', '_')}.json"
        trace_path = trace_dir / f"{run_id.replace('|', '_')}.json"
        if not sol_path.exists(): problems.append({"solution_missing": run_id}); continue
        if not trace_path.exists() and row.get("algorithm") not in CDR:
            problems.append({"trace_missing": run_id}); continue
        try:
            payload = json.loads(sol_path.read_text(encoding="utf-8")); solution = solution_from_dict(payload["solution"])
            instance = load_instance(input_root / "instances" / f"{row['instance_id']}.json").instance
            issues = validate_recovery_solution(instance, solution); metrics = recompute_recovery_metrics(instance, solution)
            if issues: problems.append({"independent_validation_failed": run_id, "issues": [str(x) for x in issues]}); continue
            if tuple(metrics[:2]) != (row.get("cmax"), row.get("recovery_count")):
                problems.append({"metrics_mismatch": run_id, "recorded": [row.get("cmax"), row.get("recovery_count")], "recomputed": list(metrics[:2])}); continue
            trace_payload = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {}
            if row.get("algorithm") == "KG-ALNS-B2" and not all(k in trace_payload for k in ("trace", "weight_history", "operator_stats", "final_weights")):
                problems.append({"kg_trace_fields_missing": run_id}); continue
            validated += 1
        except Exception as exc:
            problems.append({"artifact_error": run_id, "error": repr(exc)})
    runner_state_path = out / "runner_state.json"
    if runner_state_path.exists():
        state = json.loads(runner_state_path.read_text(encoding="utf-8-sig"))
        if state.get("status") not in ("COMPLETED", None) or state.get("exit_code", 0) not in (0, None):
            problems.append({"runner_state": state})
    else:
        problems.append("runner_state.json missing")
    result_files = [p for p in (runs_path, out / "experiment_protocol.json") if p.exists()]
    protocol_payload = json.loads((out / "experiment_protocol.json").read_text(encoding="utf-8")) if (out / "experiment_protocol.json").exists() else {}
    manifest = {"runs_jsonl": sha256(runs_path) if runs_path.exists() else None, "experiment_protocol": sha256(out / "experiment_protocol.json") if (out / "experiment_protocol.json").exists() else None}
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "actual_records": len(rows), "validated_records": validated, "algorithm_counts": counts, "expected_records": 184, "problems": problems, "all_valid": not problems and len(rows) == 184, "git_commit": protocol_payload.get("git_head") or git_head(root), "acceptance_code_commit": git_head(root), "result_file_sha256": manifest}
    if report["all_valid"]:
        report["completion_time"] = report["checked_at"]
        (out / "FORMAL_EXPERIMENT_COMPLETED.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if (out / "formal_acceptance_report.json").exists(): (out / "formal_acceptance_report.json").unlink()
        print("FORMAL EXPERIMENT COMPLETED: 184/184, ALL VALID")
        return 0
    if (out / "FORMAL_EXPERIMENT_COMPLETED.json").exists(): (out / "FORMAL_EXPERIMENT_COMPLETED.json").unlink()
    (out / "formal_acceptance_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"FORMAL EXPERIMENT NOT COMPLETE: {len(rows)}/184; problems={len(problems)}")
    return 1

if __name__ == "__main__": raise SystemExit(main())
