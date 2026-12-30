"""Incremental KG-V2 runner. Historical files are always read-only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from .kg_alns import run_kg_alns, solution_structure_signature
from .phase5_experiments import solution_from_dict, solution_to_dict
from .phase5_generator import instance_hash
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "work/zenodo_ipps_case/stage2"
sys.path.insert(0, str(STAGE))
from run_baseline_comparison import kgcfg, load_case, OPS, SCENARIOS, SEEDS
from run_nine_formal import cfg as full_cfg

DATA = ROOT / "work/zenodo_ipps_case/nine_cases"
OUT = ROOT / "reports/kg_v2_knowledge_ablation"
RAW = ROOT / "work/kg_v2_knowledge_ablation"
BASELINE = "074d5992e23359a80e49a2f8d3ec206552057026"
BASE_OPS = OPS[:3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def dump(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        with path.open("x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def csvwrite(path, rows):
    rows = list(rows)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def base_config(seed, seconds=180):
    return replace(kgcfg(seed, seconds), enabled_operators=BASE_OPS,
                   compute_associations=False)


def configs(seed=101):
    result = {"ALNS-Base": asdict(base_config(seed)),
              "NoJoint": asdict(kgcfg(seed, 180)),
              "Full": asdict(full_cfg(seed, 180))}
    for name in ("NoJoint", "Full"):
        different = {k for k in result[name] if result[name][k] != result["ALNS-Base"][k]}
        expected = {"enabled_operators", "compute_associations"}
        if different != expected:
            raise ValueError(f"unexpected config difference {name}: {different}")
    return result


def readrows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def verify(inst, sol, cmax=None, nrec=None):
    issues = validate_recovery_solution(inst, sol)
    metrics = recompute_recovery_metrics(inst, sol)
    if issues or (cmax is not None and metrics[0] != cmax) or (
            nrec is not None and metrics[1] != nrec):
        raise ValueError(f"independent validation failed: {issues}, metrics={metrics[:2]}")
    if metrics[1] > inst.recovery_limit or inst.recovery_limit != 1:
        raise ValueError("budget differs from B=1")
    return metrics[:2]


def inputs(name):
    return {n: sha(DATA / n) for n in (
        f"{name}.json", f"{name}_graph.json", f"{name}_initial_solution.json")}


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, history, seen = [], [], set()
    for algorithm, filename in (("Full", "formal_b2_B1.jsonl"),
                                ("NoJoint", "nojoint_runs.jsonl")):
        for row in readrows(DATA / filename):
            name, seed = row["scenario"], row["seed"]
            key = (algorithm, name, seed)
            if key in seen:
                raise ValueError(f"duplicate historical task {key}")
            seen.add(key)
            errors = []
            try:
                inst, _, initial = load_case(name)
                verify(inst, initial)
                final = solution_from_dict(row.get("final_solution") or row["solution"])
                verify(inst, final, row["final_cmax"], row["final_recovery_count"])
                assert row["instance_hash"] == instance_hash(inst), "instance_hash"
                assert row["budget"] == 1 and row.get("seconds", row.get("time_limit_s")) == 180
                assert row["validation_ok"] and row["status"] == "COMPLETED"
                if algorithm == "Full":
                    assert solution_structure_signature(solution_from_dict(row["initial_solution"])) == solution_structure_signature(initial)
                else:
                    assert (row["initial_cmax"], row["initial_recovery_count"]) == tuple(recompute_recovery_metrics(inst, initial)[:2])
                trace = row["trace"]
                assert trace and trace[0]["diversity_state_signature"] == solution_structure_signature(initial), "initial structural signature"
                allowed = set(OPS if algorithm == "Full" else OPS[:-1])
                assert all(t["operator"] in allowed and t["knowledge_analysis_enabled"] for t in trace)
                assert all(set(t["operator_selection_probabilities"]) == allowed for t in trace)
                assert all(abs(sum(t["operator_selection_probabilities"].values())-1) < 0.00001 for t in trace)
                assert seed in SEEDS and name in SCENARIOS
                raw = dict(row, algorithm=algorithm, source_file=filename,
                           input_sha256=inputs(name), comparable=True)
                history.append(raw)
            except Exception as exc:
                errors.append(repr(exc))
            rows.append(dict(algorithm=algorithm, scenario=name, seed=seed,
                             comparable=not errors, errors=" | ".join(errors),
                             source_file=filename, source_sha256=sha(DATA / filename)))
    for a in ("Full", "NoJoint"):
        for n in SCENARIOS:
            for s in SEEDS:
                if (a, n, s) not in seen:
                    rows.append(dict(algorithm=a, scenario=n, seed=s,
                                     comparable=False, errors="MISSING", source_file="",
                                     source_sha256=""))
    csvwrite(OUT / "02_historical_data_audit.csv", rows)
    dump(OUT / "01_baseline_configuration.json", {
        "baseline_commit": BASELINE, "configurations_seed101": configs(),
        "seeds": SEEDS, "source": ["run_nine_formal.cfg", "run_baseline_comparison.kgcfg"],
        "historical_config_caveat": "历史原始记录未保存完整参数，采用对应冻结提交的实际驱动函数及Trace交叉核验。历史并发、CPU占用和硬件负荷未记录。",
        "workers": 1, "new_execution_concurrency": 1, "time_unit": "ms in raw, seconds in tables",
        "constraints": "同一CP-SAT模型，DAG、工件互斥、机器互斥、资格门控、全局B=1及两阶段字典序",
        "release_scope": "普通邻域选中工件全部路线和机器变量可调，全部资格恢复变量可调，全部时序重新排序",
        "knowledge_off": "仅调度关键路径、机器负荷和随机信息，无资格共享、预算关联、融合评分和联合动作",
        "historical_base_found": False,
        "random_alns_equivalence": "历史Random仅随机算子且为M系列，非本次三个算子的Z系列Base，不复用",
        "historical_summary_comparable": sum(r["comparable"] for r in rows),
    })
    return history


def behavior(row):
    trace = row.get("trace", [])
    calls = Counter(t["operator"] for t in trace)
    repair = [t for t in trace if t.get("repair_status") is not None]
    def avg_count(key):
        vals = [t["released_decision_counts"][key] for t in trace
                if key in t.get("released_decision_counts", {})]
        return sum(vals)/len(vals) if vals else None
    return {
        "iterations": row.get("iterations"), "trace_iterations": len(trace),
        "operator_calls": dict(calls),
        "feasible_candidates": sum(t.get("candidate_feasible", False) for t in trace),
        "current_improvements": sum(
            t.get("candidate_feasible", False) and
            (t["candidate_cmax"], t["candidate_recovery_count"]) <
            (t["current_cmax_before"], t["current_recovery_before"]) for t in trace),
        "best_updates": sum(t.get("best_updated", False) for t in trace),
        "repair_calls": len(repair),
        "repair_total_s": sum(t["repair_time_s"] for t in repair) if all("repair_time_s" in t for t in repair) else None,
        "average_released_jobs": avg_count("jobs"),
        "average_released_y": avg_count("route_choice_variables"),
        "average_released_x": avg_count("assignment_variables"),
        "average_released_q": avg_count("released_qualification_variables"),
    }


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "ortools": importlib.metadata.version("ortools"),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/"j_rqs").glob("*.py"))}}


def resume_compatible(previous, current):
    """Compare solver sources, inputs and parameters across report commits."""
    def comparable(value):
        value = json.loads(json.dumps(value))
        env = value["environment"]
        env.pop("git_commit", None)
        env["source_sha256"] = {
            k.replace("\\", "/"): v for k, v in env["source_sha256"].items()
        }
        # Driver/report fixes do not change the frozen search implementation.
        for name in ("j_rqs/kg_v2_ablation.py", "j_rqs/kg_v2_summary.py"):
            env["source_sha256"].pop(name, None)
        return value
    return comparable(previous) == comparable(current)


def run():
    history = audit()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    manifest = {"environment": environment(), "configurations": configs(),
                "historical_inputs": {f: sha(DATA/f) for f in ("formal_b2_B1.jsonl", "nojoint_runs.jsonl")},
                "inputs": {n: inputs(n) for n in SCENARIOS}, "concurrency": 1}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not resume_compatible(old, manifest):
            raise ValueError("resume manifest differs; refusing to mix versions/config/inputs")
        manifest = old
    else:
        dump(manifest_path, manifest, exclusive=True)
    file = OUT / "03_alns_base_runs.jsonl"
    done = {}
    for row in readrows(file):
        key = row["run_id"]
        if key in done:
            raise ValueError(f"duplicate task {key}")
        inst, _, _ = load_case(row["scenario"])
        verify(inst, solution_from_dict(row["final_solution"]), row["final_cmax"], row["final_recovery_count"])
        if row["input_sha256"] != inputs(row["scenario"]) or row["config"] != json.loads(json.dumps(asdict(base_config(row["seed"])))):
            raise ValueError(f"resume mismatch {key}")
        if not (RAW / row["trace_file"]).exists():
            raise ValueError(f"missing trace {key}")
        done[key] = row
    for name in SCENARIOS:
        inst, _, initial = load_case(name)
        verify(inst, initial)
        for seed in SEEDS:
            key = f"{name}_seed{seed}_ALNS_Base"
            if key in done:
                continue
            cfg = base_config(seed)
            dump(RAW/"status.json", {"status": "RUNNING", "task": key, "completed": len(done), "planned": 45,
                                      "utc": datetime.now(timezone.utc).isoformat()})
            started = time.perf_counter()
            result = run_kg_alns(inst, cfg, initial_solution=initial, graph=None)
            elapsed = time.perf_counter()-started
            final = result.best_solution
            metrics = verify(inst, final)
            trace = list(result.trace)
            if any(t["operator"] not in BASE_OPS or t["knowledge_analysis_enabled"] for t in trace):
                raise ValueError("knowledge-off invariant violated")
            if any(set(t["operator_selection_probabilities"]) != set(BASE_OPS) or abs(sum(t["operator_selection_probabilities"].values())-1)>0.00001 for t in trace):
                raise ValueError("operator probability normalization")
            tracefile = f"traces/{key}.json"
            dump(RAW/tracefile, {"trace": trace, "weight_history": result.weight_history,
                                "operator_stats": result.operator_stats, "final_weights": result.final_weights}, exclusive=True)
            solfile = OUT / "solutions" / f"{key}.json"
            dump(solfile, solution_to_dict(final), exclusive=True)
            row = {"run_id": key, "scenario": name, "seed": seed, "algorithm": "ALNS-Base",
                   "budget": 1, "time_limit_s": 180, "instance_hash": instance_hash(inst),
                   "input_sha256": inputs(name), "initial_signature": solution_structure_signature(initial),
                   "initial_cmax": recompute_recovery_metrics(inst, initial)[0],
                   "initial_recovery_count": recompute_recovery_metrics(inst, initial)[1],
                   "final_cmax": metrics[0], "final_recovery_count": metrics[1],
                   "elapsed_s": elapsed, "status": result.status, "validation_ok": True,
                   "config": asdict(cfg), "environment": manifest["environment"],
                   "iterations": result.iterations, "trace_file": tracefile,
                   "trace_sha256": sha(RAW/tracefile), "solution_file": str(solfile.relative_to(ROOT)),
                   "solution_sha256": sha(solfile), "final_solution": solution_to_dict(final)}
            row["search_behavior"] = behavior(dict(row, trace=trace))
            with file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
                f.flush()
                os.fsync(f.fileno())
            done[key] = row
            print(json.dumps({"completed": len(done), "planned": 45, "run_id": key,
                              "cmax": metrics[0]/1000, "nrec": metrics[1], "elapsed_s": elapsed}), flush=True)
    if manifest["historical_inputs"] != {f: sha(DATA/f) for f in manifest["historical_inputs"]}:
        raise ValueError("historical files changed")
    dump(RAW/"status.json", {"status": "ALL_RUNS_VALIDATED", "completed": len(done), "planned": 45})
    from .kg_v2_summary import summarize
    summarize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("audit", "run", "summarize"))
    args = p.parse_args()
    if args.command == "audit":
        print(json.dumps({"valid_history": len(audit()), "configurations": configs()}, ensure_ascii=False, indent=2))
    elif args.command == "summarize":
        from .kg_v2_summary import summarize
        summarize()
    else:
        try:
            run()
        except Exception as exc:
            dump(RAW/"status.json", {"status": "ERROR", "error": repr(exc), "utc": datetime.now(timezone.utc).isoformat()})
            raise


if __name__ == "__main__":
    main()
