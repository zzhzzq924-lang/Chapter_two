"""Re-run only A/MILP with a strict process-level wall-clock cutoff.

The historical 772-row ledger is never edited.  This produces a separate
ledger and a combined audit candidate in which only A/MILP rows are replaced.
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
ROOT = HERE.parents[2]
MATRIX = HERE / "experiment_matrix.csv"
RAW = HERE / "raw"
WORKER = HERE / "hard_cutoff_milp_worker.py"


def read_rows() -> list[dict[str, str]]:
    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            row for row in csv.DictReader(handle)
            if row.get("group") == "A" and row.get("configuration") == "MILP"
        ]


def flatten(row: dict) -> dict:
    return {
        key: json.dumps(value, ensure_ascii=False, sort_keys=True)
        if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    flat = [flatten(row) for row in rows]
    for row in flat:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def timeout_record(row: dict[str, str], protocol_hash: str, elapsed: float) -> dict:
    return {
        "group": "A",
        "case_id": row["case_id"],
        "instance_id": row["case_id"],
        "algorithm": "MILP",
        "algorithm_version": "MILP-HIGHS-HARD-CUTOFF",
        "seed": 0,
        "run_id": f"A|{row['case_id']}|MILP-HARD-CUTOFF|0|{row['time_limit_s']}",
        "protocol_hash": protocol_hash,
        "workers": int(row.get("workers") or 1),
        "time_limit_s": float(row["time_limit_s"]),
        "status": "TIMEOUT_HARD_CUTOFF",
        "solver_status_name": "PROCESS_TIMEOUT",
        "validation_ok": False,
        "makespan": None,
        "recovery_count": None,
        "best_solution": None,
        "actual_time_s": elapsed,
        "end_to_end_time_s": elapsed,
        "hard_cutoff": True,
        "error_type": "subprocess.TimeoutExpired",
        "error": "process exceeded frozen end-to-end cap",
    }


def run_one(row: dict[str, str], protocol_hash: str, input_dir: Path) -> dict:
    input_path = input_dir / f"{row['case_id']}.json"
    ready_path = input_path.with_suffix(".ready")
    if ready_path.exists():
        ready_path.unlink()
    input_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    cap = float(row["time_limit_s"])
    process_started = time.perf_counter()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        [sys.executable, str(WORKER), str(input_path)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=creationflags,
    )
    ready_deadline = process_started + 30.0
    while not ready_path.exists() and time.perf_counter() < ready_deadline:
        time.sleep(0.01)
    if not ready_path.exists():
        process.kill()
        process.communicate()
        elapsed = time.perf_counter() - process_started
        return {
            **timeout_record(row, protocol_hash, elapsed),
            "status": "FAILED",
            "solver_status_name": "WORKER_STARTUP_TIMEOUT",
            "error_type": "WorkerStartupTimeout",
        }
    started = time.perf_counter()
    try:
        stdout, stderr = process.communicate(timeout=cap)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        elapsed = time.perf_counter() - started
        result = timeout_record(row, protocol_hash, elapsed)
        result["worker_startup_time_s"] = started - process_started
        return result
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        return {
            **timeout_record(row, protocol_hash, elapsed),
            "status": "FAILED",
            "solver_status_name": "WORKER_EXIT",
            "error_type": "WorkerProcessError",
            "error": (stderr or stdout)[-2000:],
        }
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return {
            **timeout_record(row, protocol_hash, elapsed),
            "status": "FAILED",
            "solver_status_name": "EMPTY_WORKER_OUTPUT",
            "error_type": "WorkerOutputError",
            "error": stderr[-2000:],
        }
    try:
        result = json.loads(lines[-1])
    except json.JSONDecodeError:
        return {
            **timeout_record(row, protocol_hash, elapsed),
            "status": "FAILED",
            "solver_status_name": "INVALID_WORKER_OUTPUT",
            "error_type": "JSONDecodeError",
            "error": lines[-1][-2000:],
        }
    # Parent time includes interpreter startup and serialization.  Use it for
    # the formal end-to-end field, while retaining the worker's solver timing.
    result["hard_cutoff"] = True
    result["worker_startup_time_s"] = started - process_started
    result["parent_end_to_end_time_s"] = elapsed
    result["end_to_end_time_s"] = elapsed
    result["actual_time_s"] = elapsed
    if elapsed > cap:
        result["status"] = "TIMEOUT_HARD_CUTOFF"
        result["solver_status_name"] = "PROCESS_DEADLINE_AFTER_RETURN"
        result["validation_ok"] = False
        result["best_solution"] = None
        result["makespan"] = None
        result["recovery_count"] = None
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-hash", required=True)
    args = parser.parse_args()
    rows = read_rows()
    input_dir = RAW / "hard_cutoff_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    output = RAW / "a_milp_hardcutoff.jsonl"
    records: list[dict] = []
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = run_one(row, args.protocol_hash, input_dir)
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            print(json.dumps({"case_id": row["case_id"], "status": record.get("status"),
                              "elapsed_s": record.get("end_to_end_time_s")}, ensure_ascii=False),
                  flush=True)
    write_csv(RAW / "a_milp_hardcutoff.csv", records)
    print(json.dumps({"records": len(records), "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
