"""Worker for one strict Phase-5K A/300-second row."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHASE5J = ROOT / "work" / "phase5_formal_experiments_v3"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PHASE5J) not in sys.path:
    sys.path.insert(0, str(PHASE5J))

from run_formal_v3 import (  # noqa: E402
    _case_instance,
    _common,
    _protocol_payload,
    _run_milp,
    run_row,
)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: a_300s_worker.py ROW_JSON")
    row_path = Path(sys.argv[1])
    row = json.loads(row_path.read_text(encoding="utf-8"))
    ready_path = row_path.with_suffix(".ready")
    payload, protocol_hash = _protocol_payload()
    ready_path.write_text("ready\n", encoding="utf-8")
    instance, source_kind, source_path = _case_instance(row)
    if row.get("configuration") == "MILP":
        result = _run_milp(
            row, instance, protocol_hash, 300.0, source_kind, source_path
        )
    else:
        result = run_row(
            row, payload, protocol_hash, 300.0, True, {}
        )
    result["hard_cutoff_worker_pid"] = os.getpid()
    result["a_300s_cap_s"] = 300.0
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
