"""One isolated Phase-5K A300 run.

The worker writes the potentially large trace to a file rather than stdout.
It imports the Phase-5J runner but does not modify its code or its ledgers.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PHASE5J = ROOT / "work" / "phase5_formal_experiments_v3"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from work.phase5_formal_experiments_v3 import run_formal_v3 as base  # noqa: E402


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit("usage: a300_worker.py ROW_JSON RESULT_JSON READY_FILE")
    row_path, result_path, ready_path = map(Path, sys.argv[1:])
    row = json.loads(row_path.read_text(encoding="utf-8"))
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    ready_path.write_text("ready\n", encoding="utf-8")
    try:
        payload, source_hash = base._protocol_payload()
        result = base.run_row(
            row, payload, source_hash, 300.0, True, {},
        )
        result["phase5k_protocol_hash"] = protocol["protocol_hash"]
        result["protocol_hash"] = protocol["protocol_hash"]
        result["phase5k_group"] = "K300-A"
        result["phase5k_worker_pid"] = os.getpid()
        result["phase5k_hard_cutoff"] = True
        result["phase5k_time_limit_s"] = 300.0
        result["run_id"] = (
            f"K300-A|{row['case_id']}|{row['configuration']}|"
            f"{row.get('seed', '0')}|300"
        )
    except Exception as exc:  # preserve engineering failures as data
        result = {
            "run_id": f"K300-A|{row.get('case_id')}|{row.get('configuration')}|"
                      f"{row.get('seed', '0')}|300",
            "group": "K300-A",
            "case_id": row.get("case_id"),
            "algorithm": row.get("configuration"),
            "seed": int(row.get("seed") or 0),
            "protocol_hash": protocol["protocol_hash"],
            "phase5k_protocol_hash": protocol["protocol_hash"],
            "phase5k_group": "K300-A",
            "phase5k_hard_cutoff": True,
            "phase5k_time_limit_s": 300.0,
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "validation_ok": False,
            "best_solution": None,
        }
    temporary = result_path.with_suffix(result_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(result_path)
    print(json.dumps({"status": result.get("status"), "run_id": result.get("run_id")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
