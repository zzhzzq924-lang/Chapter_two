"""Run all frozen Phase-5J A rows at a strict 300-second cap.

The historical Phase-5J ledger is untouched.  This runner writes a separate
72-row A/300s ledger and resumes by deterministic run_id.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE5J = ROOT / "work" / "phase5_formal_experiments_v3"
MATRIX = PHASE5J / "experiment_matrix.csv"
WORKER = HERE / "a_300s_worker.py"
SEEDS = (101, 102, 103, 104, 105)


def rows() -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("group") != "A":
                continue
            if row.get("configuration") == "MILP" or row.get("configuration") == "CP-SAT":
                if int(row.get("seed") or 0) == 0:
                    row["time_limit_s"] = "300.0"
                    output.append(row)
            elif row.get("configuration") == "KG-ALNS-V3":
                # The frozen matrix contains the ten Phase-5J seeds.  Stage
                # 5K fixes the new A/300s seed set to 101--105, so materialize
                # one row per case and replace its seed explicitly.
                if int(row.get("seed") or 0) != 101:
                    continue
                for seed in SEEDS:
                    clone = dict(row)
                    clone["seed"] = str(seed)
                    clone["time_limit_s"] = "300.0"
                    output.append(clone)
    return output


def flatten(row: dict) -> dict:
    return {
        key: json.dumps(value, ensure_ascii=False, sort_keys=True)
        if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def write_csv(path: Path, rows_: list[dict]) -> None:
    flat = [flatten(row) for row in rows_]
    fields: list[str] = []
    for row in flat:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def timeout_record(row: dict[str, str], elapsed: float, reason: str) -> dict:
    return {
        "run_id": f"K|A300|{row['case_id']}|{row['configuration']}|{row.get('seed','0')}|300",
        "group": "A", "phase": "a_300s", "case_id": row["case_id"],
        "algorithm": row["configuration"], "seed": int(row.get("seed") or 0),
        "time_budget_s": 300.0, "status": "TIMEOUT_HARD_CUTOFF",
        "solver_status_name": reason, "validation_ok": False,
        "best_solution": None, "makespan": None, "recovery_count": None,
        "actual_time_s": elapsed, "end_to_end_time_s": elapsed,
        "hard_cutoff": True, "error_type": "subprocess.TimeoutExpired",
        "error": "A/300s process exceeded strict end-to-end cap",
        "instance_source_path": row.get("instance_file"),
    }


def run_one(row: dict[str, str], input_dir: Path) -> dict:
    run_id = f"K|A300|{row['case_id']}|{row['configuration']}|{row.get('seed','0')}|300"
    input_path = input_dir / (run_id.replace("|", "_") + ".json")
    ready_path = input_path.with_suffix(".ready")
    if ready_path.exists():
        ready_path.unlink()
    input_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    process_started = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, str(WORKER), str(input_path)],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    startup_deadline = process_started + 60.0
    while not ready_path.exists() and time.perf_counter() < startup_deadline:
        time.sleep(0.02)
    if not ready_path.exists():
        process.kill()
        process.communicate()
        return timeout_record(row, time.perf_counter() - process_started, "WORKER_STARTUP_TIMEOUT")
    ready_at = time.perf_counter()
    remaining = max(0.0, 300.0 - (ready_at - process_started))
    try:
        stdout, stderr = process.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return timeout_record(row, time.perf_counter() - process_started, "PROCESS_TIMEOUT")
    elapsed = time.perf_counter() - process_started
    if process.returncode != 0:
        result = timeout_record(row, elapsed, "WORKER_EXIT")
        result["status"] = "FAILED"
        result["error_type"] = "WorkerProcessError"
        result["error"] = (stderr or stdout)[-4000:]
        return result
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        result = timeout_record(row, elapsed, "EMPTY_WORKER_OUTPUT")
        result["status"] = "FAILED"
        return result
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError:
        result = timeout_record(row, elapsed, "INVALID_WORKER_OUTPUT")
        result["status"] = "FAILED"
        result["error_type"] = "JSONDecodeError"
        return result
    result["phase"] = "a_300s"
    result["run_id"] = run_id
    result["hard_cutoff"] = True
    result["parent_solver_time_s"] = elapsed
    result["end_to_end_time_s"] = elapsed
    result["actual_time_s"] = elapsed
    if elapsed > 300.05:
        result["status"] = "TIMEOUT_HARD_CUTOFF"
        result["validation_ok"] = False
        result["best_solution"] = None
        result["makespan"] = None
        result["recovery_count"] = None
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "a_300s_raw.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cases", nargs="*", default=None,
                        help="optional case-id subset for parallel resumable batches")
    parser.add_argument("--algorithms", nargs="*", default=None,
                        help="optional subset: MILP, CP-SAT, KG-ALNS-V3")
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="optional seed subset; MILP/CP-SAT use seed 0")
    args = parser.parse_args(argv)
    planned = rows()
    if args.cases:
        wanted = set(args.cases)
        planned = [row for row in planned if row.get("case_id") in wanted]
    if args.algorithms:
        wanted = set(args.algorithms)
        planned = [row for row in planned if row.get("configuration") in wanted]
    if args.seeds is not None:
        wanted_seeds = {int(seed) for seed in args.seeds}
        planned = [row for row in planned if int(row.get("seed") or 0) in wanted_seeds]
    if args.limit is not None:
        planned = planned[:max(0, args.limit)]
    existing = {}
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                existing[str(item.get("run_id"))] = item
    input_dir = HERE / "a_300s_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    records = dict(existing)
    for row in planned:
        run_id = f"K|A300|{row['case_id']}|{row['configuration']}|{row.get('seed','0')}|300"
        if run_id in records:
            continue
        result = run_one(row, input_dir)
        records[run_id] = result
        ordered = [records[key] for key in sorted(records)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            for item in ordered:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        write_csv(args.output.with_suffix(".csv"), ordered)
        print(json.dumps({"run_id": run_id, "status": result.get("status"),
                          "validation_ok": result.get("validation_ok")}, ensure_ascii=False), flush=True)
    print(json.dumps({
        "planned": len(planned), "records": len(records),
        "failed": sum(item.get("status") == "FAILED" for item in records.values()),
        "hard_timeouts": sum(item.get("status") == "TIMEOUT_HARD_CUTOFF" for item in records.values()),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
