"""Run the complete data conversion and structure validation pipeline."""

from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path


ROOT = Path(__file__).parent
PROJECT = ROOT.parents[1]
STEPS = ("extract_operations.py", "build_routes.py", "build_qualification_scenario.py", "build_case.py", "validate_case.py")


def main() -> None:
    for step in STEPS:
        print(f"=== {step} ===", flush=True)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, "-B", str(ROOT / step)], cwd=PROJECT, env=env, check=True)
    print("PIPELINE PASS")


if __name__ == "__main__":
    main()
