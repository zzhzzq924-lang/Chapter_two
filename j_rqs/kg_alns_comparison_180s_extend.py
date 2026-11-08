"""Extension batch for the 180-second comparison experiment.

This module runs only the four additional frozen states requested after the
first PR #10 batch.  Solver and ALNS configuration is imported from the
original 180-second adapter; no algorithm implementation is duplicated.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from .kg_alns_comparison_180s import (
    ALGORITHMS,
    CHECKPOINTS,
    RUN_SCHEMA,
    _algorithm_config,
    _config_payload,
    _pairwise,
    _record,
    _run_alns,
    _run_cpsat,
    _write_outputs,
)
from .kg_alns_comparison_pilot import _load_inputs
from .kg_medium_benchmark import canonical_hash, file_hash
from .phase5_experiments import solution_to_dict


EXTENSION_KEYS = (
    ("KG_MED_M03", 101), ("KG_MED_M03", 103),
    ("KG_MED_M06", 101), ("KG_MED_M06", 103),
)
DEFAULT_OUTPUT = Path("work/kg_alns_comparison_180s_extend_v1")
REPORT_OUTPUT = Path("reports/kg_alns_comparison_180s_v1")


def _load_extension_states():
    _, _, all_states = _load_inputs()
    # _load_inputs validates the complete phase6 source and creates the same
    # state shape used by the PR #10 driver.  It initially materializes the
    # four pilot states; this second lookup loads the full source independently
    # without changing any solver configuration.
    from .kg_reward_comparison import SOURCE, _validate_source
    source_protocol, instances, _ = _validate_source(SOURCE)
    states = []
    for instance_id, seed in EXTENSION_KEYS:
        data = instances[instance_id]
        initial_record = data[f"initial_{seed}"]
        state = {
            "instance_id": instance_id, "seed": seed, "data": data,
            "instance": data["bundle"].instance, "graph": data["graph"],
            "initial": initial_record.solution, "initial_record": initial_record,
            "instance_hash": data["bundle"].instance_hash,
            "instance_file_sha256": data["input"]["instance_file_sha256"],
            "graph_file_sha256": data["input"]["graph_file_sha256"],
        }
        if state["initial"] is None:
            raise ValueError(f"missing initial solution: {instance_id}/{seed}")
        states.append(state)
    return source_protocol, states


def _load_flat_rows(path: Path):
    raw_map = {}
    raw_path = path / "runs.jsonl"
    if raw_path.exists():
        for raw_line in raw_path.read_text(encoding="utf-8").splitlines():
            if raw_line.strip():
                raw = json.loads(raw_line)
                raw_map[raw.get("run_id")] = raw
    rows = []
    with (path / "comparison_results.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for field in ("seed", "cmax", "recovery_count", "iterations"):
                if row.get(field) in (None, ""):
                    row[field] = None
                elif field == "seed":
                    row[field] = int(row[field])
                else:
                    row[field] = int(float(row[field]))
            for field in ("initial_generation_time_s", "initial_time_s", "search_time_s", "total_time_s"):
                row[field] = float(row[field]) if row.get(field) not in (None, "") else None
            for field in ("validation_ok", "makespan_optimal", "recovery_count_optimal"):
                row[field] = str(row.get(field, "")).lower() == "true"
            raw = raw_map.get(row.get("run_id"), {})
            row["initial_solution_sha256"] = raw.get("initial_solution_sha256")
            row["instance_file_sha256"] = raw.get("instance_file_sha256")
            row["graph_file_sha256"] = raw.get("graph_file_sha256")
            row["batch"] = "original_M01_M08"
            rows.append(row)
    return rows


def _write_merged_report(report_output: Path, original_rows, extension_rows,
                         original_checkpoints: Path, extension_checkpoints: Path,
                         protocol, validation):
    rows = original_rows + extension_rows
    fields = [
        "instance_id", "seed", "algorithm", "source", "batch", "cmax",
        "recovery_count", "status", "validation_ok", "initial_generation_time_s",
        "initial_time_s", "search_time_s", "total_time_s", "iterations",
        "termination_reason", "makespan_optimal", "recovery_count_optimal",
        "makespan_bound", "recovery_count_bound", "stage1_status", "stage2_status",
    ]
    with (report_output / "comparison_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)

    with (report_output / "convergence_checkpoints.csv").open("w", encoding="utf-8", newline="") as out_handle:
        writer = csv.writer(out_handle)
        writer.writerow(["instance_id", "seed", "algorithm", "checkpoint_s", "cmax", "recovery_count", "source_time_s", "source_iteration", "source", "batch"])
        for path, batch in ((original_checkpoints, "original_M01_M08"), (extension_checkpoints, "extended_M03_M06")):
            with path.open(encoding="utf-8", newline="") as in_handle:
                for row in csv.DictReader(in_handle):
                    writer.writerow([row.get(key) for key in ("instance_id", "seed", "algorithm", "checkpoint_s", "cmax", "recovery_count", "source_time_s", "source_iteration", "source")] + [batch])

    by_algorithm = {}
    for algorithm in ALGORITHMS:
        subset = [row for row in rows if row["algorithm"] == algorithm]
        valid = [row for row in subset if row.get("validation_ok")]
        by_algorithm[algorithm] = {
            "runs": len(subset), "valid": len(valid),
            "mean_cmax": statistics.mean([int(row["cmax"]) for row in valid]) if valid else None,
            "mean_recovery_count": statistics.mean([int(row["recovery_count"]) for row in valid]) if valid else None,
            "mean_search_time_s": statistics.mean([float(row["search_time_s"]) for row in subset]) if subset else None,
            "mean_total_time_s": statistics.mean([float(row["total_time_s"]) for row in subset]) if subset else None,
            "mean_iterations": statistics.mean([int(row["iterations"]) for row in subset if row.get("iterations") is not None]) if any(row.get("iterations") is not None for row in subset) else None,
            "proven_optimal": sum(bool(row.get("makespan_optimal") and row.get("recovery_count_optimal")) for row in subset),
        }
    summary = {"schema": "KGALNSComparison180Merged/v1", "run_count": len(rows), "original_run_count": len(original_rows), "extension_run_count": len(extension_rows), "pairwise": _pairwise(rows), "by_algorithm": by_algorithm}
    (report_output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    validation_payload = {
        "schema": "KGALNSComparison180Merged/v1", "rows": len(rows),
        "original_rows": len(original_rows), "extension_rows": len(extension_rows),
        "all_valid": all(row.get("validation_ok") for row in rows),
        "all_budget_ok": all(row.get("recovery_count") is None or int(row["recovery_count"]) <= 3 for row in rows),
        "input_hashes": protocol["input_hashes"], "output_hashes": {},
    }
    for name in ("comparison_results.csv", "convergence_checkpoints.csv", "summary.json", "experiment_protocol.json"):
        validation_payload["output_hashes"][name] = file_hash(report_output / name)
    (report_output / "validation_report.json").write_text(json.dumps(validation_payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    readme = _render_readme(summary, validation_payload, protocol)
    (report_output / "README.md").write_text(readme, encoding="utf-8")
    return summary, validation_payload


def _render_readme(summary, validation, protocol):
    pairs = { (row["instance_id"], int(row["seed"])): row for row in summary["pairwise"] }
    lines = [
        "# KG-ALNS主要对比实验：180秒固定搜索预算（8组）", "",
        "本报告合并PR #10原有M01/M08四组与本次新增M03/M06四组。四种算法和全部180秒参数保持不变，共32次运行；未执行其余32组。", "",
        "## 数据范围与公平性", "",
        "所有算法使用相同的实例、种子、冻结初始解、路线空间、机器资格、资格恢复预算、工序先后、机器互斥约束和字典序目标。初始解生成最多20秒CP-SAT，实际耗时单独记录，不计入180秒搜索/求解预算；CP-SAT使用相同初始解作为hint，ALNS直接从同一解开始。", "",
        "Ordinary-ALNS是项目内部三算子基线，不代表外部文献复现；Random-ALNS仍使用相同资格恢复变量和预算约束。", "",
        "## 批次区分", "",
        "- 原有批次：KG_MED_M01/101、M01/103、M08/101、M08/103，共16条。", "- 新增批次：KG_MED_M03/101、M03/103、M06/101、M06/103，共16条。", "",
        "## 验证", "",
        f"合并记录{validation['rows']}条，原有{validation['original_rows']}条，新增{validation['extension_rows']}条；独立验证：{'通过' if validation['all_valid'] else '未全部通过'}；资格预算：{'通过' if validation['all_budget_ok'] else '未全部通过'}。", "",
        "CP-SAT中间可行解在现有两阶段接口中不可可靠取得，60/120/180秒检查点标记为N/A；ALNS检查点来自各自180秒运行的真实best-so-far时间轨迹。", "",
        "## 合并平均指标", "",
        "| 算法 | 平均Cmax | 平均恢复资格数 | 平均总时间(s) | 平均迭代次数 |", "|---|---:|---:|---:|---:|",
    ]
    for algorithm in ALGORITHMS:
        item = summary["by_algorithm"][algorithm]
        lines.append(f"| {algorithm} | {item['mean_cmax']:.2f} | {item['mean_recovery_count']:.2f} | {item['mean_total_time_s']:.4f} | {item['mean_iterations'] if item['mean_iterations'] is not None else 'N/A'} |")
    lines += ["", "完整逐运行结果见`comparison_results.csv`，检查点见`convergence_checkpoints.csv`，输入和输出哈希见`experiment_protocol.json`与`validation_report.json`。", "", f"代码基线：`{protocol['git_baseline']}`。"]
    return "\n".join(lines) + "\n"


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists():
        raise FileExistsError("extension output already exists; refusing to overwrite")
    if not report_output.exists():
        raise FileNotFoundError("PR #10 report directory is missing")
    source_protocol, states = _load_extension_states()
    rows = []
    for state in states:
        for algorithm in ALGORITHMS:
            row = _run_cpsat(state) if algorithm == "CP-SAT" else _run_alns(state, algorithm)
            row["run_id"] = f"{row['instance_id']}|seed{row['seed']}|{row['algorithm']}|extension"
            row["batch"] = "extended_M03_M06"
            rows.append(row)
            print(f"completed {row['run_id']} status={row['status']} valid={row['validation_ok']}", flush=True)
    protocol = {
        "schema": "KGALNSComparison180Extension/v1", "git_baseline": __import__("subprocess").run(["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True).stdout.strip(),
        "parent_experiment": "work/kg_alns_comparison_180s_v1", "states": [list(key) for key in EXTENSION_KEYS],
        "algorithms": list(ALGORITHMS), "run_count": len(rows), "search_time_limit_s": 180.0,
        "cp_sat_time_limit_s": 180.0, "repair_time_limit_s": 2.0, "max_iterations": 10000, "workers": 1,
        "checkpoint_seconds": list(CHECKPOINTS), "source_protocol_sha256": file_hash(Path("work/phase6_medium_benchmark_v1/protocol.json")),
        "input_hashes": [{"instance_id": state["instance_id"], "seed": state["seed"], "instance_file_sha256": state["instance_file_sha256"], "graph_file_sha256": state["graph_file_sha256"], "instance_hash": state["instance_hash"], "initial_solution_sha256": canonical_hash(solution_to_dict(state["initial"]))} for state in states],
        "python": sys.version,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    # Produce the independent raw extension records.  The staging report is
    # intentionally kept inside the new work directory and never mixed with
    # the original phase6/phase8 data.
    staging = output / "report_export"
    _write_outputs(output, staging, rows, protocol)
    original_dir = Path("work/kg_alns_comparison_180s_v1")
    original_rows = _load_flat_rows(original_dir)
    extension_rows = _load_flat_rows(output)
    for row in extension_rows:
        row["batch"] = "extended_M03_M06"
    for row in original_rows:
        row["batch"] = "original_M01_M08"
    # Copy the 16-row extension raw artifacts into the extension root and then
    # update the PR #10 report with a separate 32-row merged view.
    original_protocol = json.loads((Path("work/kg_alns_comparison_180s_v1") / "experiment_protocol.json").read_text(encoding="utf-8"))
    merged_protocol = dict(original_protocol)
    merged_protocol.update({
        "schema": "KGALNSComparison180Merged/v1", "git_baseline": protocol["git_baseline"],
        "original_protocol": "work/kg_alns_comparison_180s_v1/experiment_protocol.json",
        "extension_protocol": str((output / "experiment_protocol.json").as_posix()),
        "original_states": [["KG_MED_M01", 101], ["KG_MED_M01", 103], ["KG_MED_M08", 101], ["KG_MED_M08", 103]],
        "extension_states": [list(key) for key in EXTENSION_KEYS], "run_count": 32,
        "original_run_count": 16, "extension_run_count": 16,
        "input_hashes": original_protocol.get("input_hashes", []) + protocol.get("input_hashes", []),
    })
    (report_output / "experiment_protocol.json").write_text(json.dumps(merged_protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    summary, validation = _write_merged_report(report_output, original_rows, extension_rows, original_dir / "convergence_checkpoints.csv", output / "convergence_checkpoints.csv", merged_protocol, {})
    return rows, summary, validation


def finalize_existing(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    """Finalize a completed extension when only post-processing was interrupted."""
    output, report_output = Path(output), Path(report_output)
    if not output.exists():
        raise FileNotFoundError("extension output directory is missing")
    protocol = json.loads((output / "experiment_protocol.json").read_text(encoding="utf-8"))
    extension_rows = _load_flat_rows(output)
    if len(extension_rows) != 16:
        raise ValueError(f"expected 16 extension rows, got {len(extension_rows)}")
    for row in extension_rows:
        row["batch"] = "extended_M03_M06"
    original_dir = Path("work/kg_alns_comparison_180s_v1")
    original_rows = _load_flat_rows(original_dir)
    for row in original_rows:
        row["batch"] = "original_M01_M08"
    original_protocol = json.loads((original_dir / "experiment_protocol.json").read_text(encoding="utf-8"))
    merged_protocol = dict(original_protocol)
    merged_protocol.update({
        "schema": "KGALNSComparison180Merged/v1", "git_baseline": protocol["git_baseline"],
        "original_protocol": str((original_dir / "experiment_protocol.json").as_posix()),
        "extension_protocol": str((output / "experiment_protocol.json").as_posix()),
        "original_states": [["KG_MED_M01", 101], ["KG_MED_M01", 103], ["KG_MED_M08", 101], ["KG_MED_M08", 103]],
        "extension_states": [list(key) for key in EXTENSION_KEYS], "run_count": 32,
        "original_run_count": 16, "extension_run_count": 16,
        "input_hashes": original_protocol.get("input_hashes", []) + protocol.get("input_hashes", []),
    })
    (report_output / "experiment_protocol.json").write_text(json.dumps(merged_protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return _write_merged_report(report_output, original_rows, extension_rows, original_dir / "convergence_checkpoints.csv", output / "convergence_checkpoints.csv", merged_protocol, {})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.finalize_existing:
        finalize_existing(args.output, args.report_output)
    else:
        run(args.output, args.report_output)


if __name__ == "__main__":
    main()
