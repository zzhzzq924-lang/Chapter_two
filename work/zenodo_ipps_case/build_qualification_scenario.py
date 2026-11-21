"""Build an explicitly simulated qualification-recovery scenario."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).parent
DATA = ROOT / "data"
CATEGORY_BY_TYPE = {"turning": "TURNING", "milling": "MILLING", "drilling": "DRILLING", "cutoff": "CUTOFF", "boring": "BORING", "reaming": "REAMING"}
CURRENT = {"TURNING": [1, 2], "MILLING": [4, 5], "DRILLING": [1, 2, 3, 7], "CUTOFF": [1, 2, 3], "BORING": [1, 2], "REAMING": [5, 7]}
RECOVERABLE = {"TURNING": [3], "MILLING": [6], "DRILLING": [8], "CUTOFF": [], "BORING": [3], "REAMING": []}


def main() -> None:
    payload = json.loads((DATA / "original_operations.json").read_text(encoding="utf-8"))
    categories = {}
    basic = {}
    for rows in payload["jobs"].values():
        for row in rows:
            category = CATEGORY_BY_TYPE[row["operation_type"]]
            categories[category] = {"category_id": category, "family": category, "feature_class": "SOURCE_OPERATION_TYPE", "description": f"Source operation type: {row['operation_type']}"}
            basic.setdefault(category, set()).update(row["machine_ids"])
    machines = []
    for machine_id in range(1, 9):
        machine_categories = sorted(category for category, ids in basic.items() if machine_id in ids)
        machines.append({"machine_id": machine_id, "basic_categories": machine_categories})
    scenario = {"source": "simulation_extension", "qualification_note": "Zenodo supplies process and time data, not qualification states; all a/h/B values below are simulated.", "recovery_limit": 1, "categories": categories, "machines": machines, "currently_qualified": CURRENT, "recoverable": RECOVERABLE}
    for category in categories:
        overlap = set(CURRENT.get(category, [])) & set(RECOVERABLE.get(category, []))
        if overlap:
            raise ValueError(f"qualification overlap for {category}: {sorted(overlap)}")
        allowed = set(basic[category])
        if not (set(CURRENT.get(category, [])) | set(RECOVERABLE.get(category, []))).issubset(allowed):
            raise ValueError(f"qualification references machine without basic capability for {category}")
    (DATA / "process_categories.json").write_text(json.dumps(list(categories.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA / "qualification_scenario.json").write_text(json.dumps(scenario, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"categories": len(categories), "recoverable_pairs": sum(len(v) for v in RECOVERABLE.values()), "B": 1}, ensure_ascii=False))


if __name__ == "__main__":
    main()
