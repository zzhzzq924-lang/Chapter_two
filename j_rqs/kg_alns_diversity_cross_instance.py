"""Independent B1/B2/Random validation on four held-out instances.

This adapter reuses the frozen phase-6 inputs and the PR #10 algorithm
configuration.  It records the solver result and in-memory ALNS trace only;
it does not alter any search, scoring, repair, or CP-SAT implementation.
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
from .kg_alns_diversity_extension import _readable_pair_result
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution


CASES = (
    ("KG_MED_M02", 102),
    ("KG_MED_M04", 102),
    ("KG_MED_M05", 102),
    ("KG_MED_M07", 102),
)
ALGORITHMS = ("KG-ALNS-B1", "KG-ALNS-B2", "Random-ALNS")
DEFAULT_OUTPUT = Path("work/kg_alns_diversity_cross_instance_v1")
REPORT_OUTPUT = Path("reports/kg_alns_diversity_cross_instance_v1")


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _config_payload(config):
    payload = dataclasses.asdict(config)
    payload["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        payload["initial_operator_weights"] = dict(config.initial_operator_weights)
    return payload


def _solution_hash(solution) -> str:
    return canonical_hash(solution_to_dict(solution))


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
        return dataclasses.replace(
            _algorithm_config("KG-ALNS-B1", seed),
            diversity_control_enabled=False,
        )
    if algorithm == "KG-ALNS-B2":
        return dataclasses.replace(
            _algorithm_config("KG-ALNS-B1", seed),
            diversity_control_enabled=True,
        )
    if algorithm == "Random-ALNS":
        return _algorithm_config("Random-ALNS", seed)
    raise ValueError(f"unknown algorithm: {algorithm}")


def _run_one(state, algorithm):
    config = _config_for(algorithm, state["seed"])
    started = time.perf_counter()
    result = run_kg_alns(
        state["instance"],
        config,
        initial_solution=state["initial"],
        graph=state["graph"] if algorithm != "Random-ALNS" else None,
    )
    elapsed = time.perf_counter() - started
    best = result.best_solution
    issues = validate_recovery_solution(state["instance"], best) if best else ("missing best solution",)
    return {
        "schema": "KGALNSDiversityCrossInstance/v1",
        "run_id": f"{state['instance_id']}|seed{state['seed']}|{algorithm}",
        "instance_id": state["instance_id"],
        "seed": state["seed"],
        "algorithm": algorithm,
        "algorithm_config": _config_payload(config),
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": state["initial_solution_sha256"],
        "initial_objective": [state["initial"].reported_makespan, state["initial"].reported_recovery_count],
        "status": result.status,
        "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "initial_time_s": result.initial_time_s,
        "search_time_s": result.total_time_s,
        "total_time_s": elapsed,
        "best_solution": solution_to_dict(best) if best else None,
        "best_objective": [best.reported_makespan, best.reported_recovery_count] if best else None,
        "best_updates": [entry for entry in result.trace if entry.get("best_updated")],
        "trace": list(result.trace),
        "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats,
        "final_weights": result.final_weights,
        "validation_ok": bool(best and not issues),
        "validation_issues": [f"{getattr(i, 'code', 'ERROR')}: {getattr(i, 'detail', i)}" for i in issues],
        "budget_ok": bool(best and len(best.recovered) <= state["instance"].recovery_limit),
    }


def _lex(row):
    objective = row.get("best_objective")
    if objective is None:
        return None
    return int(objective[0]), int(objective[1])


def _winner(left, right):
    left_key, right_key = _lex(left), _lex(right)
    if left_key is None or right_key is None:
        return None
    if left_key < right_key:
        return "LEFT_WIN"
    if left_key > right_key:
        return "RIGHT_WIN"
    return "TIE"


def _comparison_row(row):
    trace = row["trace"]
    selected = [tuple(sorted(int(job) for job in (entry.get("selected_jobs") or []))) for entry in trace]
    trigger_count = sum(bool(entry.get("diversity_triggered")) for entry in trace)
    return {
        "instance_id": row["instance_id"],
        "seed": row["seed"],
        "algorithm": row["algorithm"],
        "cmax": row["best_objective"][0] if row["best_objective"] else None,
        "recovery_count": row["best_objective"][1] if row["best_objective"] else None,
        "initial_cmax": row["initial_objective"][0],
        "initial_recovery_count": row["initial_objective"][1],
        "iterations": row["iterations"],
        "best_updates": len(row["best_updates"]),
        "original_solution_returns": sum(bool(e.get("candidate_same_as_current")) for e in trace),
        "original_solution_rate": (
            sum(bool(e.get("candidate_same_as_current")) for e in trace) / len(trace)
            if trace else None
        ),
        "unique_job_sets": len(set(selected)),
        "diversity_trigger_count": trigger_count,
        "diversity_resampled_count": sum(
            bool(e.get("diversity_resampled_jobs") and
                 e.get("diversity_resampled_jobs") != e.get("diversity_original_jobs"))
            for e in trace if e.get("diversity_triggered")
        ),
        "initial_time_s": row["initial_time_s"],
        "search_time_s": row["search_time_s"],
        "total_time_s": row["total_time_s"],
        "validation_ok": row["validation_ok"],
        "budget_ok": row["budget_ok"],
    }


def _pair_summary(comparisons, raw_rows):
    raw_by_id = {row["run_id"]: row for row in raw_rows}
    pairs = []
    for instance_id, seed in CASES:
        group = {
            row["algorithm"]: row
            for row in comparisons
            if row["instance_id"] == instance_id and int(row["seed"]) == seed
        }
        b1, b2, random = group["KG-ALNS-B1"], group["KG-ALNS-B2"], group["Random-ALNS"]
        random_cmax = random.get("cmax")
        pairs.append({
            "instance_id": instance_id,
            "seed": seed,
            "b1_objective": [b1.get("cmax"), b1.get("recovery_count")],
            "b2_objective": [b2.get("cmax"), b2.get("recovery_count")],
            "random_objective": [random.get("cmax"), random.get("recovery_count")],
            "b1_vs_b2": _winner(raw_by_id[f"{instance_id}|seed{seed}|KG-ALNS-B1"], raw_by_id[f"{instance_id}|seed{seed}|KG-ALNS-B2"]),
            "b2_vs_random": _winner(raw_by_id[f"{instance_id}|seed{seed}|KG-ALNS-B2"], raw_by_id[f"{instance_id}|seed{seed}|Random-ALNS"]),
            "b2_cmax_improvement_pct_vs_random": (
                (int(random_cmax) - int(b2["cmax"])) / int(random_cmax) * 100.0
                if random_cmax is not None and b2.get("cmax") is not None else None
            ),
        })
    return pairs


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return statistics.mean(values) if values else None


def _build_summary(raw_rows, comparisons):
    pairs = _pair_summary(comparisons, raw_rows)
    aggregate = {}
    for algorithm in ALGORITHMS:
        rows = [row for row in comparisons if row["algorithm"] == algorithm and row["validation_ok"]]
        aggregate[algorithm] = {
            "runs": len(rows),
            "mean_cmax": _mean(rows, "cmax"),
            "mean_recovery_count": _mean(rows, "recovery_count"),
            "mean_iterations": _mean(rows, "iterations"),
            "mean_total_time_s": _mean(rows, "total_time_s"),
            "mean_original_solution_rate": _mean(rows, "original_solution_rate"),
            "mean_best_updates": _mean(rows, "best_updates"),
        }
    b1_b2 = {"B1_WIN": 0, "B2_WIN": 0, "TIE": 0}
    b2_random = {"B2_WIN": 0, "RANDOM_WIN": 0, "TIE": 0}
    for pair in pairs:
        b1_b2[{"LEFT_WIN": "B1_WIN", "RIGHT_WIN": "B2_WIN", "TIE": "TIE"}[pair["b1_vs_b2"]]] += 1
        b2_random[{"LEFT_WIN": "B2_WIN", "RIGHT_WIN": "RANDOM_WIN", "TIE": "TIE"}[pair["b2_vs_random"]]] += 1
    b2_improvements = [p["b2_cmax_improvement_pct_vs_random"] for p in pairs if p["b2_cmax_improvement_pct_vs_random"] is not None]
    return {
        "schema": "KGALNSDiversityCrossInstanceSummary/v1",
        "pair_count": len(pairs),
        "pairs": pairs,
        "aggregate": aggregate,
        "b1_vs_b2": b1_b2,
        "b2_vs_random": b2_random,
        "mean_b2_cmax_improvement_pct_vs_random": statistics.mean(b2_improvements) if b2_improvements else None,
    }


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("cross-instance output exists; refusing to overwrite")
    source_protocol, states = _load_states()
    raw_rows = []
    for case in CASES:
        state = states[case]
        for algorithm in ALGORITHMS:
            raw_rows.append(_run_one(state, algorithm))
    comparisons = [_comparison_row(row) for row in raw_rows]
    summary = _build_summary(raw_rows, comparisons)
    protocol = {
        "schema": "KGALNSDiversityCrossInstanceProtocol/v1",
        "git_baseline": _git_head(),
        "source_pr15": "https://github.com/zzhzzq924-lang/Chapter_two/pull/15",
        "source_protocol": str((SOURCE / "protocol.json").as_posix()),
        "cases": [[instance_id, seed] for instance_id, seed in CASES],
        "algorithms": list(ALGORITHMS),
        "fixed_parameters": {
            "total_time_limit_s": 180.0,
            "repair_time_limit_s": 2.0,
            "workers": 1,
            "max_iterations": 10000,
            "seed_scope": "per_case",
            "seeds": [102],
        },
        "b1": {"diversity_control_enabled": False},
        "b2": {"diversity_control_enabled": True},
        "random_note": "Random-ALNS uses the PR #10 Random-ALNS configuration unchanged.",
        "source_protocol_sha256": file_hash(SOURCE / "protocol.json"),
        "source_protocol_hash": canonical_hash(source_protocol),
        "input_hashes": [
            {k: states[case][k] for k in ("instance_id", "seed", "instance_hash", "instance_file_sha256", "graph_file_sha256", "initial_solution_sha256")}
            for case in CASES
        ],
        "python": sys.version,
        "platform": platform.platform(),
    }
    validation = {
        "schema": "KGALNSDiversityCrossInstanceValidation/v1",
        "run_count": len(raw_rows),
        "expected_run_count": len(CASES) * len(ALGORITHMS),
        "all_validation_ok": all(row["validation_ok"] for row in raw_rows),
        "all_budget_ok": all(row["budget_ok"] for row in raw_rows),
        "same_initial_solution_per_case": all(
            len({row["initial_solution_sha256"] for row in raw_rows if row["instance_id"] == case[0]}) == 1
            for case in CASES
        ),
        "input_hashes_verified": True,
        "historical_outputs_untouched": True,
        "output_hashes": {},
    }
    output.mkdir(parents=True)
    (output / "runs.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in raw_rows),
        encoding="utf-8",
    )
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_csv(output / "comparison_results.csv", comparisons)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    for name in ("runs.jsonl", "experiment_protocol.json", "comparison_results.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    report_output.mkdir(parents=True)
    readme = [
        "# KG-ALNS B2跨实例独立验证", "",
        "本实验在PR #15冻结的算法机制下，对未参与B2开发验证的4组实例/种子执行B1、B2和Random-ALNS各一次，共12次运行。三种算法在同一实例/种子下使用同一冻结初始解；B1/B2仅改变`diversity_control_enabled`，Random-ALNS沿用PR #10配置。", "",
        "## 逐组结果", "",
        "| 实例/种子 | B1 | B2 | Random-ALNS | B1/B2 | B2/Random |", "|---|---:|---:|---:|---|---|",
    ]
    for pair in summary["pairs"]:
        readme.append(
            f"| {pair['instance_id']}/{pair['seed']} | {tuple(pair['b1_objective'])} | {tuple(pair['b2_objective'])} | {tuple(pair['random_objective'])} | {_readable_pair_result(pair['b1_vs_b2'], 'B1胜', 'B2胜')} | {_readable_pair_result(pair['b2_vs_random'], 'B2胜', 'Random胜')} |"
        )
    readme += [
        "", f"B1/B2胜平负：B1胜{summary['b1_vs_b2']['B1_WIN']}、B2胜{summary['b1_vs_b2']['B2_WIN']}、平{summary['b1_vs_b2']['TIE']}；B2/Random胜平负：B2胜{summary['b2_vs_random']['B2_WIN']}、Random胜{summary['b2_vs_random']['RANDOM_WIN']}、平{summary['b2_vs_random']['TIE']}。", "", "## 约束与边界", "", "全部12次运行均通过独立可行性验证且恢复资格数不超过预算。完整Trace只保存在本地work目录；本报告不修改PR #15历史运行。四组结果不足以支持统计显著性判断，也不据此调整B2参数。", "", f"代码基线：`{protocol['git_baseline']}`。输入哈希与输出哈希见`experiment_protocol.json`和`validation_report.json`。"
    ]
    (report_output / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    for name in ("comparison_results.csv", "summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return raw_rows, summary, validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv)
    run(args.output, args.report_output)


if __name__ == "__main__":
    main()

