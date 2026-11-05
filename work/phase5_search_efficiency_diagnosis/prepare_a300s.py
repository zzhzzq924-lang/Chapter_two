"""Freeze the Phase-5K A-group 300-second matrix without solving it."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5J = HERE.parent / "phase5_formal_experiments_v3"
SOURCE_MATRIX = PHASE5J / "experiment_matrix.csv"
OUT_MATRIX = HERE / "a300_matrix.csv"
OUT_PROTOCOL = HERE / "protocol.json"


def canonical_hash(payload: dict) -> str:
    material = dict(payload)
    material.pop("protocol_hash", None)
    return hashlib.sha256(
        json.dumps(material, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> None:
    with SOURCE_MATRIX.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    a_rows = [row for row in source_rows if row.get("group") == "A"]
    cases = sorted({row["case_id"] for row in a_rows})
    output: list[dict[str, str]] = []
    for case in cases:
        rows = [row for row in a_rows if row["case_id"] == case]
        for algorithm in ("MILP", "CP-SAT"):
            row = next(row for row in rows if row["configuration"] == algorithm)
            copied = dict(row)
            copied.update({
                "group": "K300-A",
                "time_limit_s": "300.0",
                "workers": "1",
                "seed": "0",
                "source_phase": "phase5J_A_snapshot",
            })
            output.append(copied)
        kg_rows = [
            row for row in rows
            if row["configuration"] == "KG-ALNS-V3"
            and int(row.get("seed") or 0) in (101, 102, 103, 104, 105)
        ]
        if len(kg_rows) != 5:
            raise RuntimeError(f"{case}: expected KG seeds 101..105")
        for row in sorted(kg_rows, key=lambda item: int(item["seed"])):
            copied = dict(row)
            copied.update({
                "group": "K300-A",
                "time_limit_s": "300.0",
                "workers": "1",
                "source_phase": "phase5J_A_snapshot",
            })
            output.append(copied)

    protocol = {
        "stage": "phase5K",
        "experiment": "A_300s",
        "source_protocol_hash": json.loads(
            (PHASE5J / "protocol.json").read_text(encoding="utf-8")
        )["protocol_hash"],
        "time_limit_s": 300.0,
        "workers": 1,
        "cases": cases,
        "algorithms": ["MILP", "CP-SAT", "KG-ALNS-V3"],
        "kg_seeds": [101, 102, 103, 104, 105],
        "runs_expected": len(output),
        "process_hard_cutoff": True,
        "independent_validation_after_solve": True,
        "historical_data_reused": False,
        "notes": (
            "Fresh 300-second runs on Phase-5J A snapshots; MILP, CP-SAT and "
            "KG-ALNS use the same instance semantics and worker count."
        ),
    }
    protocol["protocol_hash"] = canonical_hash(protocol)
    OUT_PROTOCOL.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    fields: list[str] = []
    for row in output:
        for key in row:
            if key not in fields:
                fields.append(key)
    with OUT_MATRIX.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    print(json.dumps({
        "protocol_hash": protocol["protocol_hash"],
        "cases": len(cases),
        "runs": len(output),
        "matrix": str(OUT_MATRIX),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
