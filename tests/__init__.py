"""Test package for the stage-2 J-RQS model.

Putting the path setup here lets ``python -m unittest discover -s tests -t .``
work without installing anything: the repository root and the locally installed
OR-Tools directory are added to ``sys.path``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "work" / "pylibs"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
