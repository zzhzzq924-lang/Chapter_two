"""Run the frozen A/300s matrix in bounded parallel waves.

Each child handles exactly one (instance, algorithm, seed) tuple through the
existing strict process runner.  At most 12 children are live, matching the
host's logical worker count; every tuple has its own append-safe ledger so an
interruption can resume without rerunning completed rows.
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
ROOT = HERE.parents[1]
RUNNER = HERE / "run_a_300s.py"
RAW = HERE / "raw" / "a300_parts"
CASES = [f"KIM{i:02d}_SHARED_B3_SHARED" for i in range(1, 7)] + [
    "E1_HURINK_EDATA_LA03_B3", "E1_HURINK_EDATA_LA06_B3",
    "E1_HURINK_RDATA_LA01_B3", "E1_HURINK_RDATA_LA07_B3",
    "E1_HURINK_VDATA_LA02_B3", "E1_HURINK_VDATA_LA08_B3",
]
ALGORITHMS = ("MILP", "CP-SAT", "KG-ALNS-V3")
SEEDS = {"MILP": (0,), "CP-SAT": (0,), "KG-ALNS-V3": (101, 102, 103, 104, 105)}


def rid(case: str, alg: str, seed: int) -> str:
    return f"K|A300|{case}|{alg}|{seed}|300"


def has_row(path: Path, expected: str) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if str(json.loads(line).get("run_id")) == expected:
                return True
        except json.JSONDecodeError:
            continue
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parallel", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = []
    for case in CASES:
        for alg in ALGORITHMS:
            for seed in SEEDS[alg]:
                output = RAW / f"{case}_{alg}_{seed}.jsonl"
                expected = rid(case, alg, seed)
                if not has_row(output, expected):
                    jobs.append((case, alg, seed, output, expected))
    if args.limit is not None:
        jobs = jobs[:max(0, args.limit)]
    print(json.dumps({"pending": len(jobs), "parallel": args.parallel}, ensure_ascii=False), flush=True)
    running = []
    finished = 0
    while jobs or running:
        while jobs and len(running) < max(1, args.parallel):
            case, alg, seed, output, expected = jobs.pop(0)
            log = output.with_suffix(".log")
            err = output.with_suffix(".err")
            cmd = [sys.executable, "-u", str(RUNNER), "--output", str(output),
                   "--cases", case, "--algorithms", alg, "--seeds", str(seed)]
            out_h = log.open("a", encoding="utf-8")
            err_h = err.open("a", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out_h, stderr=err_h,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            running.append((proc, out_h, err_h, case, alg, seed, expected, output))
            print(json.dumps({"event": "started", "case": case, "algorithm": alg, "seed": seed, "pid": proc.pid}, ensure_ascii=False), flush=True)
        next_running = []
        for proc, out_h, err_h, case, alg, seed, expected, output in running:
            code = proc.poll()
            if code is None:
                next_running.append((proc, out_h, err_h, case, alg, seed, expected, output))
                continue
            out_h.close(); err_h.close()
            ok = has_row(output, expected)
            finished += 1
            print(json.dumps({"event": "finished", "case": case, "algorithm": alg, "seed": seed, "pid": proc.pid, "exit_code": code, "row_saved": ok}, ensure_ascii=False), flush=True)
        running = next_running
        if running:
            time.sleep(2.0)
    print(json.dumps({"finished": finished, "remaining": len(jobs)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
