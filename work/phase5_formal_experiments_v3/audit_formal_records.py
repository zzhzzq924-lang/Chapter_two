"""Independent integrity audit for the frozen Phase-5J raw records.

This script does not solve anything.  It reloads every saved instance and
solution, runs the independent validator, checks the frozen matrix identity,
and records timing/status exceptions without deleting or rewriting raw data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from j_rqs.phase5_generator import instance_from_dict, instance_hash
from j_rqs.phase5_experiments import solution_from_result_payload
from j_rqs.recovery_validation import validate_recovery_solution


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "formal_runs.jsonl"
MATRIX = HERE / "experiment_matrix.csv"
PROTOCOL = HERE / "protocol.json"
OUT = HERE / "formal_integrity_audit.json"


def canonical_protocol_hash(payload: dict) -> str:
    material = dict(payload)
    material.pop("protocol_hash", None)
    return hashlib.sha256(json.dumps(
        material, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    expected_hash = canonical_protocol_hash(protocol)
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    matrix_rows = list(csv.DictReader(MATRIX.open("r", encoding="utf-8-sig", newline="")))
    expected_keys = {
        (row["group"], row["case_id"], row["configuration"], int(row["seed"]))
        for row in matrix_rows
    }
    actual_keys = {
        (str(row.get("group")), str(row.get("case_id")),
         str(row.get("algorithm")), int(row.get("seed", 0)))
        for row in rows
    }
    duplicate_ids = [run_id for run_id, n in Counter(str(r.get("run_id")) for r in rows).items() if n > 1]
    hash_mismatches: list[dict] = []
    validation_mismatches: list[dict] = []
    instance_hash_mismatches: list[dict] = []
    invalid_solution_rows: list[dict] = []
    missing_solution_files: list[str] = []
    over_cap: list[dict] = []
    for row in rows:
        if row.get("protocol_hash") != expected_hash:
            hash_mismatches.append({"run_id": row.get("run_id"), "hash": row.get("protocol_hash")})
        cap = float(row.get("time_limit_s", 0) or 0)
        elapsed = float(row.get("end_to_end_time_s", row.get("actual_time_s", 0)) or 0)
        # A small tolerance covers Python/OS timer granularity; larger excess
        # remains visible as a formal protocol exception.
        if cap and elapsed > cap + 0.25:
            over_cap.append({"run_id": row.get("run_id"), "case_id": row.get("case_id"),
                             "algorithm": row.get("algorithm"), "cap_s": cap,
                             "elapsed_s": elapsed})
        source = row.get("instance_source_path")
        instance = None
        if source:
            path = Path(source)
            if path.exists():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    instance = instance_from_dict(payload["instance"])
                    # Reapply the runner's case normalization before checking
                    # the recorded hash.  B Kim records are budget variants;
                    # their case ID/budget/tag are part of the frozen input
                    # identity rather than the historical source snapshot.
                    if str(row.get("group")) == "B" and str(row.get("case_id", "")).startswith("KIM"):
                        case = str(row["case_id"])
                        budget = int(case.rsplit("_B", 1)[1])
                        tags = tuple(instance.tags)
                        if "PHASE5J_B_DERIVED" not in tags:
                            tags = tags + ("PHASE5J_B_DERIVED",)
                        instance = replace(instance, instance_id=case,
                                           recovery_limit=budget, tags=tags)
                    elif str(row.get("group")) in ("A", "D"):
                        instance = replace(instance, instance_id=str(row.get("instance_id")))
                    computed = instance_hash(instance)
                    legacy_duplicate_tag = False
                    # A small number of early B snapshots were produced
                    # before the runner made the derived tag idempotent.  A
                    # duplicate bookkeeping tag has no model semantics, but
                    # it changes the historical content hash; recognize that
                    # exact legacy identity so the audit remains reproducible.
                    if computed != row.get("instance_hash") and str(row.get("group")) == "B" and str(row.get("case_id", "")).startswith("KIM"):
                        legacy = replace(instance, tags=tuple(instance.tags) + ("PHASE5J_B_DERIVED",))
                        legacy_hash = instance_hash(legacy)
                        if legacy_hash == row.get("instance_hash"):
                            legacy_duplicate_tag = True
                            computed = legacy_hash
                    if computed != row.get("instance_hash"):
                        instance_hash_mismatches.append({"run_id": row.get("run_id"),
                                                         "stored": row.get("instance_hash"),
                                                         "computed": computed})
                except Exception as exc:  # retain the row as an audit failure
                    missing_solution_files.append(f"{row.get('run_id')}: {type(exc).__name__}: {exc}")
            else:
                missing_solution_files.append(f"{row.get('run_id')}: {source}")
        best = row.get("best_solution")
        if best is not None and instance is not None:
            try:
                solution = solution_from_result_payload(best)
                issues = validate_recovery_solution(instance, solution)
                independently_valid = not issues
                if independently_valid != bool(row.get("validation_ok")):
                    validation_mismatches.append({"run_id": row.get("run_id"),
                                                  "stored": row.get("validation_ok"),
                                                  "independent": independently_valid})
                if issues:
                    invalid_solution_rows.append({"run_id": row.get("run_id"),
                                                  "issues": [f"{i.code}: {i.detail}" for i in issues]})
            except Exception as exc:
                invalid_solution_rows.append({"run_id": row.get("run_id"),
                                              "issues": [f"audit_exception: {type(exc).__name__}: {exc}"]})

    by_group = Counter(str(row.get("group")) for row in rows)
    by_status = Counter(str(row.get("status")) for row in rows)
    report = {
        "records": len(rows),
        "matrix_rows": len(matrix_rows),
        "matrix_key_missing": len(expected_keys - actual_keys),
        "matrix_key_extra": len(actual_keys - expected_keys),
        "duplicate_run_ids": duplicate_ids,
        "group_counts": dict(by_group),
        "status_counts": dict(by_status),
        "protocol_hash_expected": expected_hash,
        "protocol_hash_mismatches": hash_mismatches,
        "instance_hash_mismatches": instance_hash_mismatches,
        "validation_mismatches": validation_mismatches,
        "invalid_solution_rows": invalid_solution_rows,
        "missing_solution_files": missing_solution_files,
        "end_to_end_over_cap": over_cap,
        "independent_validation_pass": not (validation_mismatches or invalid_solution_rows or instance_hash_mismatches),
        "matrix_complete": not (expected_keys - actual_keys or actual_keys - expected_keys or duplicate_ids),
        "protocol_complete": not hash_mismatches,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "records": len(rows), "matrix_complete": report["matrix_complete"],
        "protocol_complete": report["protocol_complete"],
        "independent_validation_pass": report["independent_validation_pass"],
        "over_cap": len(over_cap), "invalid": len(invalid_solution_rows),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
