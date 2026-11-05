"""Independent audit for Phase-5K A300 records."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from j_rqs.phase5_experiments import solution_from_result_payload  # noqa: E402
from j_rqs.recovery_validation import validate_recovery_solution  # noqa: E402
from work.phase5_formal_experiments_v3 import run_formal_v3 as base  # noqa: E402

MATRIX = HERE / "a300_matrix.csv"
RAW = HERE / "a_300s_raw.jsonl"
OUT = HERE / "a300_validation_audit.json"


def main() -> None:
    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        matrix = list(csv.DictReader(handle))
    expected = {
        f"K|A300|{row['case_id']}|{row['configuration']}|{row.get('seed', '0')}|300"
        for row in matrix
    }
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()] if RAW.exists() else []
    actual = {str(row.get("run_id")) for row in rows}
    row_by_key = {
        (row["case_id"], row["configuration"], int(row.get("seed") or 0)): row
        for row in matrix
    }
    invalid: list[dict] = []
    for result in rows:
        best = result.get("best_solution")
        if best is None:
            continue
        key = (str(result.get("case_id")), str(result.get("algorithm")), int(result.get("seed") or 0))
        source_row = row_by_key.get(key)
        if source_row is None:
            invalid.append({"run_id": result.get("run_id"), "error": "matrix key missing"})
            continue
        try:
            instance, _kind, _path = base._case_instance(source_row)
            solution = solution_from_result_payload(best)
            issues = validate_recovery_solution(instance, solution)
            if issues:
                invalid.append({"run_id": result.get("run_id"), "issues": [f"{i.code}: {i.detail}" for i in issues]})
        except Exception as exc:
            invalid.append({"run_id": result.get("run_id"), "error": f"{type(exc).__name__}: {exc}"})
    report = {
        "records": len(rows),
        "expected_records": len(expected),
        "missing_run_ids": sorted(expected - actual),
        "extra_run_ids": sorted(actual - expected),
        "duplicate_run_ids": [run_id for run_id, count in Counter(str(r.get("run_id")) for r in rows).items() if count > 1],
        "status_counts": dict(Counter(str(r.get("status")) for r in rows)),
        "saved_solution_count": sum(r.get("best_solution") is not None for r in rows),
        "invalid_solution_rows": invalid,
    }
    report["pass"] = bool(
        report["records"] == report["expected_records"]
        and not report["missing_run_ids"]
        and not report["extra_run_ids"]
        and not report["duplicate_run_ids"]
        and not invalid
    )
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
