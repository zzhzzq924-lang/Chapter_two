"""Audit the separate strict A/MILP process-cutoff ledger."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "a_milp_hardcutoff.jsonl"
MATRIX = HERE / "experiment_matrix.csv"
OUT = HERE / "hard_cutoff_audit.json"


def main() -> None:
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        expected = {
            (r["group"], r["case_id"], r["configuration"], int(r["seed"]))
            for r in csv.DictReader(handle)
            if r["group"] == "A" and r["configuration"] == "MILP"
        }
    actual = {
        (str(r.get("group")), str(r.get("case_id")),
         str(r.get("algorithm")), int(r.get("seed", 0)))
        for r in rows
    }
    report = {
        "records": len(rows),
        "expected_records": len(expected),
        "key_missing": sorted(expected - actual),
        "key_extra": sorted(actual - expected),
        "duplicate_run_ids": [
            run_id for run_id, n in Counter(str(r.get("run_id")) for r in rows).items()
            if n > 1
        ],
        "status_counts": dict(Counter(str(r.get("status")) for r in rows)),
        "validation_ok_count": sum(bool(r.get("validation_ok")) for r in rows),
        "solution_count": sum(r.get("best_solution") is not None for r in rows),
        "within_cap_count": sum(
            float(r.get("end_to_end_time_s", 0)) <= float(r.get("time_limit_s", 0)) + 0.05
            for r in rows
        ),
    }
    report["pass"] = bool(
        report["records"] == report["expected_records"]
        and not report["key_missing"]
        and not report["key_extra"]
        and not report["duplicate_run_ids"]
        and report["validation_ok_count"] == 0
        and report["solution_count"] == 0
        and report["within_cap_count"] == report["records"]
    )
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
