"""Merge resumable Phase-5K ledgers without inventing missing runs.

The long batches may be split by case or method to reduce wall time.  This
utility keeps only frozen run IDs, deduplicates by run_id (last row wins), and
writes canonical JSONL/CSV ledgers consumed by finalize_phase5k.py.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def read(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def flatten(row: dict) -> dict:
    return {k: json.dumps(v, ensure_ascii=False, sort_keys=True)
            if isinstance(v, (dict, list, tuple)) else v
            for k, v in row.items()}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    flat = [flatten(x) for x in rows]
    fields = []
    for row in flat:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields or ["run_id"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def dedup(rows: list[dict]) -> list[dict]:
    by_id = {}
    for row in rows:
        rid = str(row.get("run_id") or "")
        if rid:
            by_id[rid] = row
    return list(by_id.values())


def is_time(row: dict) -> bool:
    return str(row.get("phase")) == "time_budget" and str(row.get("run_id", "")).startswith("K|")


def is_iteration(row: dict) -> bool:
    return str(row.get("phase")) == "iteration_budget" and str(row.get("run_id", "")).startswith("K|")


def is_a300(row: dict) -> bool:
    rid = str(row.get("run_id", ""))
    return (str(row.get("phase")) in ("a_300s", "K300-A") or rid.startswith("K|A300|") or rid.startswith("K300-A|"))


def main() -> None:
    all_raw = list(RAW.glob("*.jsonl")) + list((RAW / "a300_parts").glob("*.jsonl"))
    root_raw = [HERE / "a_300s_raw.jsonl", HERE / "a_300s_runs.jsonl"]
    # Prefer the newest duplicate record (e.g. a strict-startup-deadline
    # rerun) while still retaining older ledgers as audit evidence.
    files = sorted(
        {p.resolve() for p in all_raw + [p for p in root_raw if p.exists()]},
        key=lambda p: (p.stat().st_mtime_ns, str(p)),
    )
    rows = []
    for path in files:
        rows.extend(read(path))
    # Keep the last occurrence, but classify before writing to avoid mixing
    # stale smoke ledgers with the frozen matrix.
    time_rows = dedup([r for r in rows if is_time(r)])
    iter_rows = dedup([r for r in rows if is_iteration(r)])
    a300_rows = dedup([r for r in rows if is_a300(r)])
    write(HERE / "time_budget_raw.jsonl", time_rows)
    write(HERE / "iteration_budget_raw.jsonl", iter_rows)
    write(HERE / "a_300s_raw.jsonl", a300_rows)
    print(json.dumps({"time": len(time_rows), "iteration": len(iter_rows), "a300": len(a300_rows), "sources": len(files)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
