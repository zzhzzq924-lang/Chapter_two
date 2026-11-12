"""Complete 40-case B2/Random/CP-SAT comparison driver.

This is an experiment adapter only.  It reuses the frozen phase-6 inputs,
existing historical reports, and the production solver/ALNS implementations.
It never mutates historical records and writes each new run atomically so the
batch can be resumed safely.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .kg_alns import KGALNSConfig, run_kg_alns
from .kg_alns_comparison_180s import _algorithm_config as _comparison_config
from .kg_alns_comparison_pilot import _config_payload, _record_from_solution
from .kg_medium_benchmark import canonical_hash, file_hash
from .knowledge_neighborhoods import NEIGHBORHOOD_TYPES
from .phase5_experiments import load_shared_initial, solution_to_dict
from .phase5_generator import load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

INSTANCES = tuple(f"KG_MED_M{i:02d}" for i in range(1, 9))
SEEDS = (101, 102, 103, 104, 105)
ALGORITHMS = ("KG-ALNS-B2", "Random-ALNS", "CP-SAT")
ALL_CASES = tuple((i, s) for i in INSTANCES for s in SEEDS)
NEW_ALNS_CASES = {
    ("KG_MED_M01", 102), ("KG_MED_M02", 101), ("KG_MED_M02", 103),
    ("KG_MED_M03", 102), ("KG_MED_M04", 101), ("KG_MED_M04", 103),
    ("KG_MED_M05", 101), ("KG_MED_M05", 103), ("KG_MED_M06", 102),
    ("KG_MED_M07", 101), ("KG_MED_M07", 103), ("KG_MED_M08", 102),
}
INPUT_ROOT = Path("work/phase6_medium_benchmark_v1")
OUTPUT_ROOT = Path("work/kg_alns_b2_random_cpsat_40cases_v1")
REPORT_ROOT = Path("reports/kg_alns_b2_random_cpsat_40cases_v1")
HISTORY_REPORTS = (
    Path("reports/kg_alns_diversity_b2_extension_v1"),
    Path("reports/kg_alns_diversity_cross_instance_v1"),
    Path("reports/kg_alns_diversity_formal_seeds104_105_v1"),
)
CHECKPOINTS = (60, 120, 180)


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                              text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    return value


def _checkpoint(trace: Any, initial: Any, point: int) -> dict[str, Any]:
    if not trace:
        return {"cmax": None, "recovery_count": None, "source": "N/A_NO_TRACE",
                "source_time_s": None, "source_iteration": None}
    cmax, rec, source_time, source_iter = initial.reported_makespan, initial.reported_recovery_count, 0.0, 0
    for entry in trace:
        t = float(entry.get("cumulative_time_s", 0.0))
        if t > point:
            break
        cmax = entry.get("best_cmax_after", cmax)
        rec = entry.get("best_recovery_after", entry.get("best_recovery_count_after", rec))
        source_time, source_iter = t, int(entry.get("iteration", source_iter))
    return {"cmax": cmax, "recovery_count": rec, "source": "trace_best_so_far",
            "source_time_s": source_time, "source_iteration": source_iter}


def _load_state(instance_id: str, seed: int) -> dict[str, Any]:
    instance_path = INPUT_ROOT / "instances" / f"{instance_id}.json"
    graph_path = INPUT_ROOT / "graphs" / f"{instance_id}.json"
    initial_path = INPUT_ROOT / "initial_solutions" / f"{instance_id}_seed{seed}.json"
    bundle = load_instance(instance_path)
    graph = ProcessKnowledgeGraph.load_json(graph_path)
    initial = load_shared_initial(initial_path)
    if initial.solution is None or not initial.validation_ok:
        raise ValueError(f"invalid shared initial: {instance_id}/{seed}")
    issues = validate_recovery_solution(bundle.instance, initial.solution)
    if issues:
        raise ValueError(f"initial validation failed: {instance_id}/{seed}: {issues}")
    cmax, rec, _ = recompute_recovery_metrics(bundle.instance, initial.solution)
    if rec > bundle.instance.recovery_limit:
        raise ValueError(f"initial recovery budget exceeded: {instance_id}/{seed}")
    payload = json.loads(initial_path.read_text(encoding="utf-8"))
    stored_hash = payload.get("instance_hash") or bundle.instance_hash
    if stored_hash != bundle.instance_hash:
        raise ValueError(f"initial instance hash mismatch: {instance_id}/{seed}")
    return {
        "instance_id": instance_id, "seed": seed, "instance": bundle.instance,
        "graph": graph, "initial": initial.solution, "initial_cmax": cmax,
        "initial_recovery_count": rec,
        "instance_hash": bundle.instance_hash,
        "instance_file_sha256": file_hash(instance_path),
        "graph_file_sha256": file_hash(graph_path),
        "initial_file_sha256": file_hash(initial_path),
        "initial_solution_sha256": canonical_hash(solution_to_dict(initial.solution)),
    }


def _normalise_csv_row(row: dict[str, str], source: str) -> dict[str, Any]:
    out = dict(row)
    out["source"] = out.get("source") or source
    out["seed"] = int(out["seed"])
    for k in ("cmax", "recovery_count", "iterations", "best_updates", "diversity_trigger_count"):
        if k in out:
            out[k] = None if out[k] in ("", "None", "null") else int(float(out[k]))
    for k in ("total_time_s", "search_time_s", "initial_time_s", "initial_generation_time_s"):
        if k in out:
            out[k] = None if out[k] in ("", "None", "null") else float(out[k])
    for k in ("validation_ok", "budget_ok", "makespan_optimal", "recovery_count_optimal"):
        if k in out:
            out[k] = str(out[k]).lower() == "true"
    return out


def _load_history() -> dict[tuple[str, int, str], dict[str, Any]]:
    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    for folder in HISTORY_REPORTS:
        path = folder / "comparison_results.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                algorithm = raw.get("algorithm")
                if algorithm not in ALGORITHMS:
                    continue
                row = _normalise_csv_row(raw, folder.name)
                # Historical CSVs sometimes carry their own ``source=new_run``
                # label; provenance here is the immutable report directory.
                row["source"] = folder.name
                key = (row["instance_id"], row["seed"], algorithm)
                if key in rows:
                    old = rows[key]
                    if (old.get("cmax"), old.get("recovery_count")) != (row.get("cmax"), row.get("recovery_count")):
                        raise ValueError(f"conflicting historical record: {key}")
                    continue
                rows[key] = row
    return rows


def _config(algorithm: str, seed: int) -> KGALNSConfig:
    common = dict(seed=seed, total_time_limit_s=180.0, max_iterations=10000,
                  initial_time_limit_s=1.0, repair_time_limit_s=2.0,
                  adaptive_weights=True, weight_update_period=5, reaction_factor=0.3,
                  exploration_probability=0.05, initial_temperature_cmax=10.0,
                  initial_temperature_recovery=1.0, cooling_rate=0.97,
                  stagnation_threshold=10, accept_equal=True,
                  local_timing_mode="global_resequence", repair_scope_mode="global_resequence",
                  adaptive_reward_mode="informative_reward")
    if algorithm == "Random-ALNS":
        return KGALNSConfig(**common, enabled_operators=("random",), compute_associations=False)
    if algorithm == "KG-ALNS-B2":
        return KGALNSConfig(**common, enabled_operators=tuple(NEIGHBORHOOD_TYPES) + ("kg_joint",),
                            compute_associations=True, kg_joint_route_policy="alternate",
                            kg_joint_selection_mode="value_ranked", diversity_control_enabled=True)
    raise ValueError(algorithm)


def _run_alns(state: dict[str, Any], algorithm: str) -> dict[str, Any]:
    config = _config(algorithm, state["seed"])
    started = time.perf_counter()
    result = run_kg_alns(state["instance"], config, initial_solution=state["initial"],
                         graph=state["graph"] if algorithm == "KG-ALNS-B2" else None)
    elapsed = time.perf_counter() - started
    issues = validate_recovery_solution(state["instance"], result.best_solution) if result.best_solution else ("missing solution",)
    valid = result.best_solution is not None and not issues
    cmax = rec = None
    if valid:
        cmax, rec, _ = recompute_recovery_metrics(state["instance"], result.best_solution)
    trace = list(result.trace)
    row = {
        "schema": "KGALNSB2RandomCP40/v1", "instance_id": state["instance_id"], "seed": state["seed"],
        "algorithm": algorithm, "source": "new_run", "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"], "graph_file_sha256": state["graph_file_sha256"],
        "initial_file_sha256": state["initial_file_sha256"], "initial_solution_sha256": state["initial_solution_sha256"],
        "status": result.status, "cmax": cmax, "recovery_count": rec,
        "validation_ok": valid, "budget_ok": bool(valid and rec <= state["instance"].recovery_limit),
        "violations": [str(x) for x in issues], "initial_time_s": result.initial_time_s,
        "search_time_s": result.total_time_s, "total_time_s": elapsed, "iterations": result.iterations,
        "best_updates": sum(bool(e.get("best_updated")) for e in trace),
        "original_solution_rate": (sum(bool(e.get("candidate_same_as_current")) for e in trace) / len(trace) if trace else None),
        "unique_job_sets": len({tuple(e.get("selected_jobs", ())) for e in trace if e.get("selected_jobs") is not None}) or None,
        "diversity_trigger_count": sum(bool(e.get("diversity_control_triggered")) for e in trace),
        "algorithm_config": _config_payload(config),
        "checkpoints": {str(p): _checkpoint(trace, state["initial"], p) for p in CHECKPOINTS},
        "best_solution": solution_to_dict(result.best_solution) if valid else None,
        "trace": _jsonable(trace), "weight_history": _jsonable(result.weight_history),
        "operator_stats": _jsonable(result.operator_stats), "final_weights": _jsonable(result.final_weights),
    }
    return row


def _run_cpsat(state: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    outcome = solve_recovery_instance(state["instance"], RecoverySolverConfig(time_limit_s=180.0, workers=1, random_seed=state["seed"]),
                                      RecoveryScenario(hint_solution=state["initial"]))
    elapsed = time.perf_counter() - started
    issues = validate_recovery_solution(state["instance"], outcome.solution) if outcome.solution else ("missing solution",)
    valid = outcome.solution is not None and not issues
    cmax = rec = None
    if valid:
        cmax, rec, _ = recompute_recovery_metrics(state["instance"], outcome.solution)
    return {
        "schema": "KGALNSB2RandomCP40/v1", "instance_id": state["instance_id"], "seed": state["seed"],
        "algorithm": "CP-SAT", "source": "new_run", "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"], "graph_file_sha256": state["graph_file_sha256"],
        "initial_file_sha256": state["initial_file_sha256"], "initial_solution_sha256": state["initial_solution_sha256"],
        "status": outcome.status, "stage1_status": outcome.stage1_status, "stage2_status": outcome.stage2_status,
        "cmax": cmax, "recovery_count": rec, "validation_ok": valid,
        "budget_ok": bool(valid and rec <= state["instance"].recovery_limit), "violations": [str(x) for x in issues],
        "initial_time_s": 0.0, "search_time_s": elapsed, "total_time_s": elapsed,
        "iterations": None, "best_updates": None, "makespan_optimal": outcome.makespan_optimal,
        "recovery_count_optimal": outcome.recovery_count_optimal, "makespan_bound": outcome.makespan_bound,
        "recovery_count_bound": outcome.recovery_count_bound, "checkpoints": {str(p): {"cmax": None, "recovery_count": None, "source": "N/A_CP_SAT_INTERMEDIATE"} for p in CHECKPOINTS},
        "algorithm_config": {"time_limit_s": 180.0, "workers": 1, "random_seed": state["seed"], "hint_solution": True},
        "best_solution": solution_to_dict(outcome.solution) if valid else None,
    }


def _atomic_append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as h:
        h.write(json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
        h.flush()


def _read_new(path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["instance_id"], int(row["seed"]), row["algorithm"])
        if key in out:
            raise ValueError(f"duplicate new run: {key}")
        out[key] = row
    return out


def run(output: Path = OUTPUT_ROOT, worker_index: int = 0, worker_count: int = 1,
        finalize_after: bool = True, tasks_file: Path | None = None) -> None:
    if output.exists() and not (output / "raw_runs.jsonl").exists():
        raise FileExistsError(f"output exists without resumable raw_runs.jsonl: {output}")
    output.mkdir(parents=True, exist_ok=True)
    states = {(i, s): _load_state(i, s) for i, s in ALL_CASES}
    history = _load_history()
    raw = output / "raw_runs.jsonl"
    new = _read_new(raw)
    tasks = []
    for key in sorted(NEW_ALNS_CASES):
        for alg in ("KG-ALNS-B2", "Random-ALNS"):
            if key + (alg,) not in history and key + (alg,) not in new:
                tasks.append((key, alg))
    for key in ALL_CASES:
        if key not in {("KG_MED_M01",101),("KG_MED_M01",103),("KG_MED_M03",101),("KG_MED_M03",103),("KG_MED_M06",101),("KG_MED_M06",103),("KG_MED_M08",101),("KG_MED_M08",103)} and (key + ("CP-SAT",)) not in history and key + ("CP-SAT",) not in new:
            tasks.append((key, "CP-SAT"))
    protocol = {"schema": "KGALNSB2RandomCP40/v1", "git_baseline": _git_head(), "python": sys.version, "platform": platform.platform(),
                "instances": list(INSTANCES), "seeds": list(SEEDS), "algorithms": list(ALGORITHMS),
                "new_alns_cases": sorted([list(x) for x in NEW_ALNS_CASES]), "time_limit_s": 180.0, "repair_time_limit_s": 2.0, "workers": 1,
                "source_reports": [str(x) for x in HISTORY_REPORTS],
                "input_hashes": {f"{i}/seed{s}": {k: states[(i,s)][k] for k in ("instance_hash","instance_file_sha256","graph_file_sha256","initial_file_sha256","initial_solution_sha256")} for i,s in ALL_CASES}}
    (output / "experiment_protocol.json").write_text(json.dumps(_jsonable(protocol), indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    if tasks_file is not None:
        tasks = [(tuple(item[0]), item[1]) for item in json.loads(tasks_file.read_text(encoding="utf-8"))]
    tasks = [item for idx, item in enumerate(tasks) if idx % worker_count == worker_index]
    for key, alg in tasks:
        row = _run_cpsat(states[key]) if alg == "CP-SAT" else _run_alns(states[key], alg)
        _atomic_append(raw, row)
    if finalize_after:
        finalize(output)


def finalize(output: Path = OUTPUT_ROOT) -> None:
    protocol = json.loads((output / "experiment_protocol.json").read_text(encoding="utf-8"))
    rows = list(_load_history().values()) + list(_read_new(output / "raw_runs.jsonl").values())
    # Historical duplicate keys are already rejected by _load_history; new rows may only fill missing keys.
    rows_by_key = {(r["instance_id"], int(r["seed"]), r["algorithm"]): r for r in rows}
    expected = {(i,s,a) for i,s in ALL_CASES for a in ALGORITHMS}
    missing = sorted(expected - set(rows_by_key))
    if missing:
        raise RuntimeError(f"incomplete coverage: {len(missing)} missing, first={missing[:3]}")
    rows = [rows_by_key[k] for k in sorted(expected)]
    for row in rows:
        row.setdefault("source", "historical")
        row.setdefault("checkpoints", {str(p): {"cmax": None, "recovery_count": None, "source": "N/A_HISTORICAL_TRACE_NOT_SAVED"} for p in CHECKPOINTS})
    out = output
    (out / "runs.jsonl").write_text("".join(json.dumps(_jsonable(r), ensure_ascii=False, sort_keys=True)+"\n" for r in rows), encoding="utf-8")
    fields = ["instance_id","seed","algorithm","source","status","cmax","recovery_count","validation_ok","budget_ok","initial_time_s","search_time_s","total_time_s","iterations","best_updates","original_solution_rate","unique_job_sets","diversity_trigger_count","makespan_optimal","recovery_count_optimal","makespan_bound","recovery_count_bound","initial_solution_sha256"]
    with (out/"comparison_results.csv").open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); [w.writerow({f:r.get(f) for f in fields}) for r in rows]
    with (out/"convergence_checkpoints.csv").open("w",encoding="utf-8",newline="") as h:
        fields2=["instance_id","seed","algorithm","checkpoint_s","cmax","recovery_count","source_time_s","source_iteration","source"]; w=csv.DictWriter(h,fieldnames=fields2); w.writeheader()
        for r in rows:
            for p in CHECKPOINTS:
                c=r["checkpoints"].get(str(p),{}); w.writerow({"instance_id":r["instance_id"],"seed":r["seed"],"algorithm":r["algorithm"],"checkpoint_s":p,**{k:c.get(k) for k in fields2[4:]}})
    def cmp(a,b):
        if a.get("cmax") is None or b.get("cmax") is None: return "N/A"
        x=(int(a["cmax"]),int(a.get("recovery_count") or 0)); y=(int(b["cmax"]),int(b.get("recovery_count") or 0)); return "A_WIN" if x<y else "B_WIN" if x>y else "TIE"
    pair=[]
    for i,s in ALL_CASES:
        d={a:rows_by_key[(i,s,a)] for a in ALGORITHMS}; pair.append({"instance_id":i,"seed":s,"B2_vs_Random":cmp(d["KG-ALNS-B2"],d["Random-ALNS"]),"B2_vs_CP-SAT":cmp(d["KG-ALNS-B2"],d["CP-SAT"]),"Random_vs_CP-SAT":cmp(d["Random-ALNS"],d["CP-SAT"]),"B2_cmax":d["KG-ALNS-B2"].get("cmax"),"B2_recovery":d["KG-ALNS-B2"].get("recovery_count"),"Random_cmax":d["Random-ALNS"].get("cmax"),"Random_recovery":d["Random-ALNS"].get("recovery_count"),"CP-SAT_cmax":d["CP-SAT"].get("cmax"),"CP-SAT_recovery":d["CP-SAT"].get("recovery_count")})
    with (out/"paired_statistics.csv").open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(pair[0])); w.writeheader(); w.writerows(pair)
    instance_stats=[]
    for i in INSTANCES:
        item={"instance_id":i}
        for a in ALGORITHMS:
            vals=[r.get("cmax") for r in rows if r["instance_id"]==i and r["algorithm"]==a and r.get("cmax") is not None]
            rec=[r.get("recovery_count") for r in rows if r["instance_id"]==i and r["algorithm"]==a and r.get("recovery_count") is not None]
            item[f"{a}_mean_cmax"]=statistics.mean(vals) if vals else None
            item[f"{a}_stdev_cmax"]=statistics.pstdev(vals) if len(vals)>1 else None
            item[f"{a}_mean_recovery_count"]=statistics.mean(rec) if rec else None
            item[f"{a}_valid_count"]=sum(bool(r.get("validation_ok")) for r in rows if r["instance_id"]==i and r["algorithm"]==a)
        instance_stats.append(item)
    with (out/"instance_statistics.csv").open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(instance_stats[0])); w.writeheader(); w.writerows(instance_stats)
    stats={}
    for a in ALGORITHMS:
        vals=[r.get("cmax") for r in rows if r["algorithm"]==a and r.get("cmax") is not None]; rec=[r.get("recovery_count") for r in rows if r["algorithm"]==a and r.get("recovery_count") is not None]
        stats[a]={"runs":len([r for r in rows if r["algorithm"]==a]),"valid":sum(bool(r.get("validation_ok")) for r in rows if r["algorithm"]==a),"mean_cmax":statistics.mean(vals) if vals else None,"stdev_cmax":statistics.pstdev(vals) if len(vals)>1 else None,"mean_recovery_count":statistics.mean(rec) if rec else None,"proven_optimal":sum(bool(r.get("makespan_optimal") and r.get("recovery_count_optimal")) for r in rows if r["algorithm"]==a)}
    summary={"schema":"KGALNSB2RandomCP40/v1","run_count":len(rows),"new_run_count":sum(r.get("source")=="new_run" for r in rows),"by_algorithm":stats,"pairwise":pair}
    (out/"summary.json").write_text(json.dumps(_jsonable(summary),indent=2,ensure_ascii=False,sort_keys=True),encoding="utf-8")
    validation={"rows":len(rows),"expected_rows":120,"all_valid":all(bool(r.get("validation_ok")) for r in rows),"all_budget_ok":all(bool(r.get("budget_ok")) for r in rows),"missing":missing,"input_hashes":protocol.get("input_hashes",{}),"output_hashes":{}}
    for name in ("comparison_results.csv","paired_statistics.csv","instance_statistics.csv","convergence_checkpoints.csv","summary.json"): validation["output_hashes"][name]=file_hash(out/name)
    (out/"validation_report.json").write_text(json.dumps(_jsonable(validation),indent=2,ensure_ascii=False,sort_keys=True),encoding="utf-8")
    REPORT_ROOT.mkdir(parents=True,exist_ok=True)
    readme=f"# KG-ALNS B2、Random-ALNS与CP-SAT完整40组对比\n\n本报告覆盖8个中等规模实例、5个冻结种子和三种算法，共120条记录。历史记录只读复用；本批新增记录数为 **{summary['new_run_count']}**。\n\n统一使用冻结初始解、180秒搜索/求解预算、ALNS局部修复2秒、workers=1及字典序目标。历史Trace未保存的检查点明确标记N/A，不进行插值。\n\n本报告是描述性结果整理，不据此宣称统计显著性或算法优越性。\n\n详见 `comparison_results.csv`、`paired_statistics.csv`、`convergence_checkpoints.csv` 与 `validation_report.json`。代码基线：`{protocol['git_baseline']}`。\n"
    (REPORT_ROOT/"README.md").write_text(readme,encoding="utf-8")
    for name in ("comparison_results.csv","paired_statistics.csv","instance_statistics.csv","convergence_checkpoints.csv","summary.json","validation_report.json","experiment_protocol.json"):
        (REPORT_ROOT/name).write_bytes((out/name).read_bytes())


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--output",default=str(OUTPUT_ROOT)); parser.add_argument("--finalize-only",action="store_true"); parser.add_argument("--worker-index",type=int,default=0); parser.add_argument("--worker-count",type=int,default=1); parser.add_argument("--no-finalize",action="store_true"); parser.add_argument("--tasks-file"); args=parser.parse_args(); out=Path(args.output)
    if args.finalize_only:
        finalize(out)
    else:
        run(out, worker_index=args.worker_index, worker_count=args.worker_count, finalize_after=not args.no_finalize, tasks_file=Path(args.tasks_file) if args.tasks_file else None)


if __name__ == "__main__": main()
