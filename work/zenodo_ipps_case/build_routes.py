"""Convert the five source AND/OR networks into candidate route records."""

from __future__ import annotations

import itertools
import json
from pathlib import Path


ROOT = Path(__file__).parent
DATA = ROOT / "data"


def route_signature(operations: list[str]) -> str:
    return "-".join(operations)


def specs() -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = {}
    for initial, mid, tail in itertools.product((None,), (None,), (None,)):
        del initial, mid, tail
    # Each list contains the routes implied by the source graph.  The
    # precedence pairs preserve the AND branches as partial orders.
    result[1] = []
    for branch_a, branch_b in itertools.product(("o5", "o6"), ("o8", "o9")):
        ops = ["o1", "o2", "o3", "o4", branch_a, "o7", branch_b, "o10", "o11"]
        pairs = [(ops[i], ops[i + 1]) for i in range(6)]
        pairs += [(branch_b, "o10"), (branch_b, "o11")]
        result[1].append({"operations": ops, "precedences": pairs, "choices": {"OR1": branch_a, "OR2": branch_b}})
    result[2] = []
    for ops in ([f"o{i}" for i in range(1, 9)], [f"o{i}" for i in range(9, 17)]):
        result[2].append({"operations": ops, "precedences": [(ops[i], ops[i + 1]) for i in range(len(ops) - 1)], "choices": {"OR1": ops[0]}})
    result[3] = []
    for first, second, third in itertools.product(("o1", "o8"), ("o5", "o9"), ("o6", "o10")):
        ops = [first, "o2", "o3", "o4", second, third, "o7"]
        pairs = [(first, "o2"), ("o2", "o3"), ("o3", "o4"), ("o4", second), (second, third), (third, "o7")]
        result[3].append({"operations": ops, "precedences": pairs, "choices": {"OR1": first, "OR2": second, "OR3": third}})
    result[4] = []
    for first, second, third in itertools.product(("o1", "o9"), ("o5", "o10"), ("o6", "o11")):
        ops = [first, "o2", "o3", "o4", second, third, "o7", "o8"]
        pairs = [(first, "o2"), ("o2", "o3"), ("o3", "o4"), ("o4", second), (second, third), (third, "o7"), ("o7", "o8")]
        result[4].append({"operations": ops, "precedences": pairs, "choices": {"OR1": first, "OR2": second, "OR3": third}})
    result[5] = []
    for first, second in itertools.product(("o1", "o6"), ("o12", "o13")):
        left = [f"o{i}" for i in range(1, 6)] if first == "o1" else [f"o{i}" for i in range(6, 11)]
        ops = left + ["o11", second]
        pairs = [(ops[i], ops[i + 1]) for i in range(len(ops) - 1)]
        result[5].append({"operations": ops, "precedences": pairs, "choices": {"OR1": first, "OR2": second}})
    return result


def main() -> None:
    source = json.loads((DATA / "original_operations.json").read_text(encoding="utf-8"))
    all_routes: dict[str, list[dict]] = {}
    selected: dict[str, list[dict]] = {}
    for job_id, rows in specs().items():
        known = {row["operation_id"] for row in source["jobs"][str(job_id)]}
        materialized = []
        for idx, route in enumerate(rows, start=1):
            if not set(route["operations"]).issubset(known):
                raise ValueError(f"job {job_id}: route references an unknown operation")
            materialized.append({"route_id": f"R{idx:02d}", "label": f"Zenodo source route {idx}", **route, "source": {"network_page": 2, "origin": "source_network_manual_transcription"}})
        all_routes[str(job_id)] = materialized
        selected[str(job_id)] = materialized[:4]
    (DATA / "all_candidate_routes.json").write_text(json.dumps(all_routes, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA / "selected_routes.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    networks = {}
    for job_id, rows in source["jobs"].items():
        networks[job_id] = {
            "source_job": f"job_{job_id}",
            "source_page": 2,
            "origin": "source_network_manual_transcription",
            "operation_nodes": [r["operation_id"] for r in rows],
            "candidate_route_count": len(all_routes[job_id]),
            "selected_route_ids": [r["route_id"] for r in selected[job_id]],
            "route_signatures": [r["operations"] for r in all_routes[job_id]],
        }
    (DATA / "process_networks.json").write_text(json.dumps(networks, indent=2, ensure_ascii=False), encoding="utf-8")
    report = ["# Route conversion report", "", "Routes are transcribed from page 2 AND/OR diagrams.", "Selection rule: retain the lexicographically first four route signatures per job, or all routes when fewer than four exist.", ""]
    for job_id in sorted(all_routes, key=int):
        report.append(f"- J{job_id}: total={len(all_routes[job_id])}, selected={len(selected[job_id])}")
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "route_conversion.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({job: {"total": len(routes), "selected": len(selected[job])} for job, routes in all_routes.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
