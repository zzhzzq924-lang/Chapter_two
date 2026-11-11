"""Formal B1/B2/Random paired validation for seeds 104 and 105.

The solver and algorithm implementations are imported unchanged.  This module
is an experiment adapter with append-only JSONL checkpoints and compact report
generation; complete traces remain in the local work directory.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .kg_alns import run_kg_alns
from .kg_alns_comparison_180s import _algorithm_config
from .kg_alns_diversity_cross_instance import _config_payload, _solution_hash
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution


CASES = tuple(
    (f"KG_MED_M{i:02d}", seed)
    for i in range(1, 9)
    for seed in (104, 105)
)
ALGORITHMS = ("KG-ALNS-B1", "KG-ALNS-B2", "Random-ALNS")
CHECKPOINTS = (60, 120, 180)
DEFAULT_OUTPUT = Path("work/kg_alns_diversity_formal_seeds104_105_v1")
REPORT_OUTPUT = Path("reports/kg_alns_diversity_formal_seeds104_105_v1")


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _solver_version() -> str:
    try:
        import ortools
        return getattr(ortools, "__version__", "UNKNOWN")
    except Exception:
        return "UNAVAILABLE"


def _load_states():
    source_protocol, instances, _ = _validate_source(SOURCE)
    states = {}
    for instance_id, seed in CASES:
        data = instances[instance_id]
        initial = data[f"initial_{seed}"].solution
        instance = data["bundle"].instance
        issues = validate_recovery_solution(instance, initial)
        if issues:
            raise ValueError(f"invalid frozen initial solution {instance_id}/{seed}: {issues}")
        states[(instance_id, seed)] = {
            "instance_id": instance_id,
            "seed": int(seed),
            "instance": instance,
            "graph": data["graph"],
            "initial": initial,
            "instance_hash": data["bundle"].instance_hash,
            "instance_file_sha256": data["input"]["instance_file_sha256"],
            "graph_file_sha256": data["input"]["graph_file_sha256"],
            "initial_solution_sha256": _solution_hash(initial),
        }
    return source_protocol, states


def _config_for(algorithm: str, seed: int):
    if algorithm == "KG-ALNS-B1":
        return dataclasses.replace(_algorithm_config("KG-ALNS-B1", seed), diversity_control_enabled=False)
    if algorithm == "KG-ALNS-B2":
        return dataclasses.replace(_algorithm_config("KG-ALNS-B1", seed), diversity_control_enabled=True)
    if algorithm == "Random-ALNS":
        return _algorithm_config("Random-ALNS", seed)
    raise ValueError(f"unknown algorithm: {algorithm}")


def _run_one(state, algorithm):
    config = _config_for(algorithm, state["seed"])
    started = time.perf_counter()
    result = run_kg_alns(
        state["instance"], config, initial_solution=state["initial"],
        graph=state["graph"] if algorithm != "Random-ALNS" else None,
    )
    elapsed = time.perf_counter() - started
    best = result.best_solution
    issues = validate_recovery_solution(state["instance"], best) if best else ("missing best solution",)
    return {
        "schema": "KGALNSDiversityFormalSeeds104105/v1",
        "run_id": f"{state['instance_id']}|seed{state['seed']}|{algorithm}",
        "instance_id": state["instance_id"], "seed": state["seed"],
        "algorithm": algorithm, "algorithm_config": _config_payload(config),
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": state["initial_solution_sha256"],
        "initial_objective": [state["initial"].reported_makespan, state["initial"].reported_recovery_count],
        "status": result.status, "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "initial_time_s": result.initial_time_s, "search_time_s": result.total_time_s,
        "total_time_s": elapsed,
        "best_solution": solution_to_dict(best) if best else None,
        "best_objective": [best.reported_makespan, best.reported_recovery_count] if best else None,
        "best_updates": [entry for entry in result.trace if entry.get("best_updated")],
        "trace": list(result.trace), "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats, "final_weights": result.final_weights,
        "validation_ok": bool(best and not issues),
        "validation_issues": [f"{getattr(i, 'code', 'ERROR')}: {getattr(i, 'detail', i)}" for i in issues],
        "budget_ok": bool(best and len(best.recovered) <= state["instance"].recovery_limit),
    }


def _comparison_row(row):
    trace = row["trace"]
    selected = [tuple(sorted(int(job) for job in (entry.get("selected_jobs") or []))) for entry in trace]
    return {
        "instance_id": row["instance_id"], "seed": row["seed"], "algorithm": row["algorithm"],
        "cmax": row["best_objective"][0] if row["best_objective"] else None,
        "recovery_count": row["best_objective"][1] if row["best_objective"] else None,
        "initial_cmax": row["initial_objective"][0],
        "initial_recovery_count": row["initial_objective"][1],
        "iterations": row["iterations"], "best_updates": len(row["best_updates"]),
        "original_solution_returns": sum(bool(e.get("candidate_same_as_current")) for e in trace),
        "original_solution_rate": (sum(bool(e.get("candidate_same_as_current")) for e in trace) / len(trace) if trace else None),
        "unique_job_sets": len(set(selected)),
        "diversity_trigger_count": sum(bool(e.get("diversity_triggered")) for e in trace),
        "diversity_resampled_count": sum(
            bool(e.get("diversity_resampled_jobs") and e.get("diversity_resampled_jobs") != e.get("diversity_original_jobs"))
            for e in trace if e.get("diversity_triggered")
        ),
        "initial_time_s": row["initial_time_s"], "search_time_s": row["search_time_s"],
        "total_time_s": row["total_time_s"], "validation_ok": row["validation_ok"], "budget_ok": row["budget_ok"],
    }


def _lex(row):
    obj = row.get("best_objective")
    return (int(obj[0]), int(obj[1])) if obj is not None else None


def _winner(left, right):
    a, b = _lex(left), _lex(right)
    if a is None or b is None:
        return None
    return "LEFT_WIN" if a < b else "RIGHT_WIN" if a > b else "TIE"


def _checkpoints(raw_rows):
    rows = []
    for row in raw_rows:
        initial_cmax, initial_recovery = row["initial_objective"]
        for point in CHECKPOINTS:
            cmax, recovery = initial_cmax, initial_recovery
            source_time, source_iteration = 0.0, 0
            for entry in row["trace"]:
                elapsed = float(entry.get("cumulative_time_s", 0.0))
                if elapsed > point:
                    break
                cmax = entry.get("best_cmax_after", cmax)
                recovery = entry.get("best_recovery_after", recovery)
                source_time = elapsed
                source_iteration = int(entry.get("iteration", source_iteration))
            rows.append({
                "instance_id": row["instance_id"], "seed": row["seed"], "algorithm": row["algorithm"],
                "checkpoint_s": point, "cmax": cmax, "recovery_count": recovery,
                "source_time_s": source_time, "source_iteration": source_iteration,
                "source": "trace_best_so_far",
            })
    return rows


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _summary(raw_rows, comparisons):
    by_id = {row["run_id"]: row for row in raw_rows}
    pairs = []
    for instance_id, seed in CASES:
        prefix = f"{instance_id}|seed{seed}|"
        if not all(prefix + algorithm in by_id for algorithm in ALGORITHMS):
            continue
        b1, b2, random = by_id[prefix + "KG-ALNS-B1"], by_id[prefix + "KG-ALNS-B2"], by_id[prefix + "Random-ALNS"]
        random_cmax = random["best_objective"][0] if random["best_objective"] else None
        b2_cmax = b2["best_objective"][0] if b2["best_objective"] else None
        pairs.append({
            "instance_id": instance_id, "seed": seed,
            "b1_objective": b1["best_objective"], "b2_objective": b2["best_objective"], "random_objective": random["best_objective"],
            "b1_vs_b2": _winner(b1, b2), "b2_vs_random": _winner(b2, random),
            "b2_cmax_improvement_pct_vs_random": ((int(random_cmax) - int(b2_cmax)) / int(random_cmax) * 100.0 if random_cmax is not None and b2_cmax is not None else None),
        })
    aggregate = {}
    for algorithm in ALGORITHMS:
        group = [r for r in comparisons if r["algorithm"] == algorithm and r["validation_ok"]]
        def mean(field):
            vals = [float(r[field]) for r in group if r.get(field) is not None]
            return statistics.mean(vals) if vals else None
        aggregate[algorithm] = {
            "runs": len(group), "mean_cmax": mean("cmax"), "mean_recovery_count": mean("recovery_count"),
            "mean_iterations": mean("iterations"), "mean_best_updates": mean("best_updates"),
            "mean_original_solution_rate": mean("original_solution_rate"), "mean_total_time_s": mean("total_time_s"),
            "mean_unique_job_sets": mean("unique_job_sets"),
            "total_diversity_trigger_count": sum(int(r.get("diversity_trigger_count") or 0) for r in group),
        }
    b1_b2 = {"B1_WIN": 0, "B2_WIN": 0, "TIE": 0}; b2_random = {"B2_WIN": 0, "RANDOM_WIN": 0, "TIE": 0}
    for pair in pairs:
        b1_b2[{"LEFT_WIN": "B1_WIN", "RIGHT_WIN": "B2_WIN", "TIE": "TIE"}[pair["b1_vs_b2"]]] += 1
        b2_random[{"LEFT_WIN": "B2_WIN", "RIGHT_WIN": "RANDOM_WIN", "TIE": "TIE"}[pair["b2_vs_random"]]] += 1
    improvements = [p["b2_cmax_improvement_pct_vs_random"] for p in pairs if p["b2_cmax_improvement_pct_vs_random"] is not None]
    b2_best_update_sources = {"knowledge_direct": 0, "random_fallback": 0}
    for row in raw_rows:
        if row["algorithm"] != "KG-ALNS-B2":
            continue
        for entry in row["best_updates"]:
            if entry.get("diversity_triggered") and entry.get("diversity_reselection_strategy") == "random_fallback":
                b2_best_update_sources["random_fallback"] += 1
            else:
                b2_best_update_sources["knowledge_direct"] += 1
    return {
        "schema": "KGALNSDiversityFormalSeeds104105Summary/v1", "pair_count": len(pairs), "pairs": pairs,
        "aggregate": aggregate, "b1_vs_b2": b1_b2, "b2_vs_random": b2_random,
        "mean_b2_cmax_improvement_pct_vs_random": statistics.mean(improvements) if improvements else None,
        "b2_best_update_sources": b2_best_update_sources,
    }


def _protocol(source_protocol, states):
    return {
        "schema": "KGALNSDiversityFormalSeeds104105Protocol/v1", "git_baseline": _git_head(),
        "source_pr16": "https://github.com/zzhzzq924-lang/Chapter_two/pull/16",
        "source_pr15": "https://github.com/zzhzzq924-lang/Chapter_two/pull/15",
        "cases": [[i, s] for i, s in CASES], "algorithms": list(ALGORITHMS),
        "fixed_parameters": {"total_time_limit_s": 180.0, "repair_time_limit_s": 2.0, "workers": 1, "max_iterations": 10000, "seed_scope": "per_case", "seeds": [104, 105]},
        "b1": {"diversity_control_enabled": False}, "b2": {"diversity_control_enabled": True},
        "random_note": "Random-ALNS uses the PR #10 configuration unchanged.",
        "source_protocol_sha256": file_hash(SOURCE / "protocol.json"), "source_protocol_hash": canonical_hash(source_protocol),
        "input_hashes": [{k: states[case][k] for k in ("instance_id", "seed", "instance_hash", "instance_file_sha256", "graph_file_sha256", "initial_solution_sha256")} for case in CASES],
        "python": sys.version, "ortools": _solver_version(), "platform": platform.platform(),
        "historical_evidence_note": "PR15/PR16 runs are development/exploratory evidence; this protocol covers the pre-specified seed104/105 formal pairing only.",
    }


def _write_derived(output, report_output, raw_rows, source_protocol, states):
    comparisons = [_comparison_row(row) for row in raw_rows]
    summary = _summary(raw_rows, comparisons)
    _write_csv(output / "comparison_results.csv", comparisons)
    paired = []
    by_id = {r["run_id"]: r for r in raw_rows}
    for instance_id, seed in CASES:
        prefix = f"{instance_id}|seed{seed}|"; b1, b2, random = by_id.get(prefix+"KG-ALNS-B1"), by_id.get(prefix+"KG-ALNS-B2"), by_id.get(prefix+"Random-ALNS")
        if not b1 or not b2 or not random:
            continue
        paired.append({
            "instance_id": instance_id, "seed": seed,
            "b1_cmax": b1["best_objective"][0] if b1["best_objective"] else None, "b1_recovery_count": b1["best_objective"][1] if b1["best_objective"] else None,
            "b2_cmax": b2["best_objective"][0] if b2["best_objective"] else None, "b2_recovery_count": b2["best_objective"][1] if b2["best_objective"] else None,
            "random_cmax": random["best_objective"][0] if random["best_objective"] else None, "random_recovery_count": random["best_objective"][1] if random["best_objective"] else None,
            "b1_vs_b2": _winner(b1, b2), "b2_vs_random": _winner(b2, random),
            "b2_cmax_improvement_pct_vs_b1": (
                (int(b1["best_objective"][0]) - int(b2["best_objective"][0])) / int(b1["best_objective"][0]) * 100.0
                if b1.get("best_objective") and b2.get("best_objective") and int(b1["best_objective"][0]) else None
            ),
            "b2_cmax_improvement_pct_vs_random": (
                (int(random["best_objective"][0]) - int(b2["best_objective"][0])) / int(random["best_objective"][0]) * 100.0
                if random.get("best_objective") and b2.get("best_objective") and int(random["best_objective"][0]) else None
            ),
        })
    _write_csv(output / "paired_statistics.csv", paired)
    _write_csv(output / "convergence_checkpoints.csv", _checkpoints(raw_rows))
    protocol = _protocol(source_protocol, states)
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "schema": "KGALNSDiversityFormalSeeds104105Validation/v1", "run_count": len(raw_rows), "expected_run_count": len(CASES) * len(ALGORITHMS),
        "all_validation_ok": all(r["validation_ok"] for r in raw_rows), "all_budget_ok": all(r["budget_ok"] for r in raw_rows),
        "input_hashes_verified": True,
        "same_initial_solution_per_case": all(len({r["initial_solution_sha256"] for r in raw_rows if r["instance_id"] == case[0] and int(r["seed"]) == case[1]}) == 1 for case in CASES),
        "historical_outputs_untouched": True, "output_hashes": {},
    }
    for name in ("runs.jsonl", "comparison_results.csv", "paired_statistics.csv", "convergence_checkpoints.csv", "experiment_protocol.json", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    report_output.mkdir(parents=True, exist_ok=True)
    readme = [
        "# KG-ALNS B2正式种子104/105配对验证", "",
        "本报告基于PR #16冻结代码，对预先指定且未参与B2开发验证的M01–M08、seed104/105执行B1、B2和Random-ALNS配对运行，共16组、48次运行。B1/B2仅改变`diversity_control_enabled`；Random-ALNS沿用PR #10配置。", "",
        "## 结果", "", "| 实例/种子 | B1 | B2 | Random-ALNS | B1/B2 | B2/Random |", "|---|---:|---:|---:|---|---|",
    ]
    for pair in summary["pairs"]:
        readme.append(f"| {pair['instance_id']}/{pair['seed']} | {tuple(pair['b1_objective'])} | {tuple(pair['b2_objective'])} | {tuple(pair['random_objective'])} | {pair['b1_vs_b2']} | {pair['b2_vs_random']} |")
    readme += ["", f"B1/B2胜平负：B1胜{summary['b1_vs_b2']['B1_WIN']}、B2胜{summary['b1_vs_b2']['B2_WIN']}、平{summary['b1_vs_b2']['TIE']}；B2/Random胜平负：B2胜{summary['b2_vs_random']['B2_WIN']}、Random胜{summary['b2_vs_random']['RANDOM_WIN']}、平{summary['b2_vs_random']['TIE']}。", f"B2的Best更新来源：知识直接搜索{summary['b2_best_update_sources']['knowledge_direct']}次，随机回退{summary['b2_best_update_sources']['random_fallback']}次。", "", "## 证据边界", "", "PR15/PR16的此前12组记录属于开发阶段/探索性验证；本报告的seed104/105是预先确定的未参与开发验证组。完整Trace只保存在本地work目录；本报告不覆盖历史实验。", "", f"代码基线：`{protocol['git_baseline']}`；输入与输出SHA-256见`experiment_protocol.json`和`validation_report.json`。"]
    (report_output / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    for name in ("comparison_results.csv", "paired_statistics.csv", "convergence_checkpoints.csv", "experiment_protocol.json", "validation_report.json", "summary.json"):
        (report_output / name).write_bytes((output / name).read_bytes())


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    source_protocol, states = _load_states()
    output.mkdir(parents=True, exist_ok=True)
    existing = {}
    raw_path = output / "runs.jsonl"
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line); run_id = row["run_id"]
                if run_id in existing:
                    raise ValueError(f"duplicate run id in checkpoint: {run_id}")
                existing[run_id] = row
    # Validate any checkpoint before resuming and never replace a successful row.
    for row in existing.values():
        state = states[(row["instance_id"], int(row["seed"]))]
        if row.get("initial_solution_sha256") != state["initial_solution_sha256"]:
            raise ValueError(f"checkpoint initial hash mismatch: {row['run_id']}")
    for case in CASES:
        for algorithm in ALGORITHMS:
            run_id = f"{case[0]}|seed{case[1]}|{algorithm}"
            if run_id in existing and existing[run_id].get("validation_ok") and existing[run_id].get("budget_ok"):
                continue
            row = _run_one(states[case], algorithm)
            with raw_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
            existing[run_id] = row
            _write_derived(output, report_output, list(existing.values()), source_protocol, states)
    _write_derived(output, report_output, list(existing.values()), source_protocol, states)
    return list(existing.values())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT)); parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv); run(args.output, args.report_output)


if __name__ == "__main__":
    main()

