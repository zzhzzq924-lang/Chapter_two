"""Freeze the Phase-5J protocol after the outcome-blind timing pilot.

The script is deliberately deterministic and refuses to freeze when the pilot
was not produced from the current candidate protocol.  It updates the matrix
time-limit column and writes both ``protocol.json`` (the final name consumed by
analysis) and the frozen ``protocol_candidate.json`` for backward traceability.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol_candidate.json"
FINAL = HERE / "protocol.json"
PILOT = HERE / "timing_pilot.json"
MATRIX = HERE / "experiment_matrix_candidate.csv"
MATRIX_FINAL = HERE / "experiment_matrix.csv"


def canonical_hash(payload: dict) -> str:
    material = dict(payload)
    material.pop("protocol_hash", None)
    return hashlib.sha256(
        json.dumps(material, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def job_count(row: dict[str, str]) -> int:
    case = row.get("case_id", "")
    if case.startswith("KIM"):
        return 6
    path = HERE.parent / "phase5_formal_experiments" / row["instance_file"]
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return len(payload["instance"]["jobs"])


def main() -> None:
    candidate = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    old_hash = canonical_hash(candidate)
    if candidate.get("protocol_hash") != old_hash:
        raise SystemExit("candidate protocol hash is not self-consistent")
    if pilot.get("status") != "completed" or not pilot.get("records"):
        raise SystemExit("timing pilot is missing or incomplete")
    if pilot.get("protocol_hash") != old_hash:
        raise SystemExit("timing pilot was not produced from this candidate")

    candidate["frozen"] = True
    candidate["status"] = "FROZEN_PHASE5J"
    candidate["schema_version"] = "phase5j-v3-final-1"
    timing = dict(candidate.get("timing_policy", {}))
    timing["pilot_required"] = False
    timing["final_time_limits_s"] = {
        "small_jobs": 6.0,
        "large_jobs": 8.0,
    }
    timing["rule"] = "6 s for <=10 jobs; 8 s for >10 jobs; classification fixed by instance size before outcomes"
    timing["pilot_file"] = "timing_pilot.json"
    timing["pilot_protocol_hash"] = old_hash
    candidate["timing_policy"] = timing
    candidate["freeze_evidence"] = {
        "pilot_protocol_hash": old_hash,
        "pilot_records": len(pilot["records"]),
        "pilot_cases": sorted({str(r.get("case_id")) for r in pilot["records"]}),
    }
    candidate["protocol_hash"] = canonical_hash(candidate)

    # Keep a pre-freeze copy once, then update the canonical protocol files.
    prefreeze = HERE / "protocol_pre_freeze.json"
    if not prefreeze.exists():
        prefreeze.write_text(
            json.dumps(json.loads(PROTOCOL.read_text(encoding="utf-8")),
                       ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    encoded = json.dumps(candidate, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    PROTOCOL.write_text(encoded, encoding="utf-8")
    FINAL.write_text(encoded, encoding="utf-8")

    with MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(handle) if False else list(rows[0].keys())
    for row in rows:
        n_jobs = job_count(row)
        row["jobs"] = str(n_jobs)
        row["time_limit_s"] = "6.0" if n_jobs <= 10 else "8.0"
        row["protocol_hash"] = candidate["protocol_hash"]
    if "jobs" not in fields:
        fields.append("jobs")
    with MATRIX_FINAL.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    # The runner consumes the candidate path; keep it synchronized with the
    # final matrix without rewriting the original planning filename in place.
    MATRIX.write_text(MATRIX_FINAL.read_text(encoding="utf-8-sig"), encoding="utf-8-sig")

    estimate = {
        "status": "frozen",
        "protocol_hash": candidate["protocol_hash"],
        "counts": {"A": 144, "B": 88, "D": 540, "total_matrix_rows": 772},
        "nominal_cap_seconds": {"small_jobs": 6.0, "large_jobs": 8.0},
        "note": "Arithmetic estimate only; actual runtimes are read from formal raw records.",
    }
    (HERE / "resource_estimate.json").write_text(
        json.dumps(estimate, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"protocol_hash": candidate["protocol_hash"], "rows": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
