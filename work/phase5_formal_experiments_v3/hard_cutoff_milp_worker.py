"""Run one Phase-5J MILP row in a fresh process.

The parent wrapper uses the process lifetime as the end-to-end deadline.  A
worker deliberately emits one JSON object only; diagnostics stay on stderr so
the ledger remains machine-readable.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_formal_v3 import (  # noqa: E402
    _case_instance,
    _protocol_payload,
    _run_milp,
)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: hard_cutoff_milp_worker.py ROW_JSON")
    row = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ready_path = Path(sys.argv[1]).with_suffix(".ready")
    payload, protocol_hash = _protocol_payload()
    del payload  # protocol hash is the only worker-level value required here
    # The parent starts the formal solver clock only after imports and protocol
    # loading have completed.  Model materialization and HiGHS time remain in
    # the measured interval; interpreter startup is recorded separately.
    ready_path.write_text("ready\n", encoding="utf-8")
    instance, source_kind, source_path = _case_instance(row)
    result = _run_milp(
        row, instance, protocol_hash,
        float(row["time_limit_s"]), source_kind, source_path,
    )
    result["hard_cutoff_worker_pid"] = os.getpid()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
