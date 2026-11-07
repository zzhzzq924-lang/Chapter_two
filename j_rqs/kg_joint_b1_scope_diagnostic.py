"""No-solver audit for B1 route-domain scoring and exact masks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .joint_action_masks import build_joint_action_mask
from .joint_actions import propose_joint_actions
from .kg_alns import _select_joint_action_mask
from .kg_joint_b1_pilot import _score_mask_machine_check
from .kg_reward_comparison import SOURCE, _git_head, _validate_source

V2 = Path("work/phase8_kg_joint_b1_pilot_v2")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mask_sets(mask) -> dict[str, list[int]]:
    return {
        ":".join(map(str, row["operation_key"])): list(row["allowed_machines"])
        for row in mask["allowed_x"]
    }


def _match_historical_mask(graph, instance, current, actions, row):
    target = row["score_mask_machine_check"]["mask_machine_sets"]
    matching = [
        action for action in actions
        if action["q_in"] == row["ranked_q_in"]
        and action.get("q_out") == row.get("ranked_q_out")
    ]
    for action in matching:
        for raw_job, routes in action["alternative_routes"].items():
            for route in routes:
                route_change = (int(raw_job), route["route_id"])
                try:
                    mask = build_joint_action_mask(
                        graph, instance, current, action, route_change=route_change
                    )
                except ValueError as error:
                    if str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                        continue
                    raise
                if _mask_sets(mask) == target:
                    return action, route_change, mask
    return None, None, None


def _classify_v2_mismatches(instances):
    old = json.loads((V2 / "static_ranking_diagnostic.json").read_text(encoding="utf-8"))
    counts = {"A_SCORE_OMITTED_NEW_ROUTE_OPERATION": 0,
              "B_DIFFERENT_ALLOWED_MACHINE_SET": 0,
              "C_OTHER": 0}
    examples = {key: None for key in counts}
    reconstructed = 0
    unknown = []
    for row in old:
        if row["requested_mode"] != "B":
            continue
        data = instances[row["instance_id"]]
        current = data[f"initial_{row['seed']}"].solution
        actions = propose_joint_actions(data["graph"], data["bundle"].instance, current)
        action, route_change, _ = _match_historical_mask(
            data["graph"], data["bundle"].instance, current, actions, row
        )
        if action is None:
            unknown.append({"instance_id": row["instance_id"], "seed": row["seed"]})
            continue
        reconstructed += 1
        for mismatch in row["score_mask_machine_check"]["mismatches"]:
            key = tuple(mismatch["operation_key"].split(":"))
            if mismatch["score_allowed_machines"] is None and key[:2] == (
                str(route_change[0]), route_change[1]
            ):
                category = "A_SCORE_OMITTED_NEW_ROUTE_OPERATION"
            elif (mismatch["score_allowed_machines"] is not None
                  and mismatch["mask_allowed_machines"] is not None):
                category = "B_DIFFERENT_ALLOWED_MACHINE_SET"
            else:
                category = "C_OTHER"
            counts[category] += 1
            if examples[category] is None:
                examples[category] = {
                    "instance_id": row["instance_id"], "seed": row["seed"],
                    "route_change": list(route_change), "mismatch": mismatch,
                }
    return {"counts": counts, "examples": examples,
            "reconstructed_b_records": reconstructed,
            "unreconstructed_b_records": unknown,
            "total": sum(counts.values())}


def _candidate_pairs(actions, mode):
    if mode == "A":
        return [(action, None) for action in actions]
    pairs = []
    for action in actions:
        for raw_job, routes in action["alternative_routes"].items():
            pairs.extend((action, (int(raw_job), route["route_id"])) for route in routes)
    return pairs


def _post_fix_static(instances):
    records = []
    summary = {"records": 0, "scored_records": 0, "finite_scores": 0, "mask_valid": 0,
               "score_mask_exact": 0, "unsupported": 0}
    for instance_id, data in sorted(instances.items()):
        instance, graph = data["bundle"].instance, data["graph"]
        for seed in (101, 102, 103, 104, 105):
            current = data[f"initial_{seed}"].solution
            actions = propose_joint_actions(graph, instance, current)
            for attempt, mode in ((0, "A"), (2, "A"), (1, "B"), (3, "B")):
                legacy_meta, ranked_meta = {}, {}
                legacy = _select_joint_action_mask(
                    graph, instance, current, actions, attempt=attempt,
                    requested_mode=mode, selection_mode="legacy",
                    selection_metadata=legacy_meta,
                )
                ranked = _select_joint_action_mask(
                    graph, instance, current, actions, attempt=attempt,
                    requested_mode=mode, selection_mode="value_ranked",
                    selection_metadata=ranked_meta,
                )
                check = _score_mask_machine_check(
                    ranked[0], ranked_meta.get("score_machine_domains"), ranked[1]
                )
                finite = (
                    ranked_meta.get("selected_action_score") is None
                    or math.isfinite(float(ranked_meta["selected_action_score"]))
                )
                row = {
                    "instance_id": instance_id, "seed": seed, "attempt": attempt,
                    "mode": mode, "legacy_status": legacy[3], "ranked_status": ranked[3],
                    "selection_strategy": ranked_meta.get("selection_strategy"),
                    "selected_q_in": ranked[0].get("q_in") if ranked[0] else None,
                    "selected_q_out": ranked[0].get("q_out") if ranked[0] else None,
                    "route_change": list(ranked[2]) if ranked[2] else None,
                    "selected_action_rank": ranked_meta.get("selected_action_rank"),
                    "legacy_selected_action_rank": ranked_meta.get("legacy_selected_action_rank"),
                    "score": ranked_meta.get("selected_action_score"),
                    "score_components": ranked_meta.get("score_components"),
                    "indicator_scope": ranked_meta.get("indicator_scope"),
                    "mask_valid": bool(ranked[1] and ranked[1]["static_validation"]["valid"]),
                    "score_finite": finite, "machine_check": check,
                }
                records.append(row)
                summary["records"] += 1
                scored = ranked_meta.get("selection_strategy") == "value_ranked"
                summary["scored_records"] += int(scored)
                summary["finite_scores"] += int(finite and scored)
                summary["mask_valid"] += int(row["mask_valid"])
                summary["score_mask_exact"] += int(scored and check["mismatch_count"] == 0)
                summary["unsupported"] += int(ranked[3] != "MASK_READY")
    return records, summary


def _before_after_route_scores(post_records):
    old = json.loads((V2 / "static_ranking_diagnostic.json").read_text(encoding="utf-8"))
    post = {
        (row["instance_id"], row["seed"], row["mode"], row["attempt"]): row
        for row in post_records
    }
    rows = []
    for row in old:
        attempt = 0 if row["requested_mode"] == "A" else 1
        newer = post[(row["instance_id"], row["seed"], row["requested_mode"], attempt)]
        rows.append({
            "instance_id": row["instance_id"], "seed": row["seed"],
            "mode": row["requested_mode"], "attempt": attempt,
            "pre_fix_q_in": row.get("ranked_q_in"),
            "pre_fix_q_out": row.get("ranked_q_out"),
            "pre_fix_groute": (row.get("score_components") or {}).get("Groute"),
            "pre_fix_rank": row.get("value_ranked_rank"),
            "post_fix_q_in": newer.get("selected_q_in"),
            "post_fix_q_out": newer.get("selected_q_out"),
            "post_fix_route_change": newer.get("route_change"),
            "post_fix_groute": (newer.get("score_components") or {}).get("Groute"),
            "post_fix_rank": newer.get("selected_action_rank"),
        })
    return rows


def _v2_pair_details():
    paired = list(__import__("csv").DictReader((V2 / "paired_comparison.csv").open(encoding="utf-8")))
    runs = [json.loads(line) for line in (V2 / "pilot_runs.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_key = {(row["instance_id"], str(row["seed"])): row for row in runs}
    detail = []
    for row in paired:
        run = by_key[(row["instance_id"], row["seed"])]
        detail.append({**row, "iterations": run["iterations"],
                       "actual_changes": run["trace_counts"]["accepted_actual_changes"],
                       "kg_joint_best_updates": run["kg_joint_best_updates"],
                       "avg_score_time_s": run["avg_score_time_s"]})
    return detail


def run_scope_diagnostic(output: str | Path):
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"output already exists: {target}")
    source_protocol, instances, _ = _validate_source(SOURCE)
    v2_hashes = {name: _hash(V2 / name) for name in (
        "protocol.json", "pilot_runs.jsonl", "static_ranking_diagnostic.json",
        "paired_comparison.csv", "validation_report.json",
    )}
    pre = _classify_v2_mismatches(instances)
    post, post_summary = _post_fix_static(instances)
    before_after = _before_after_route_scores(post)
    target.mkdir(parents=True)
    payload = {
        "schema": "KGB1ScopeDiagnostic/v1", "git_baseline": _git_head(),
        "source_protocol_hash": _hash(SOURCE / "protocol.json"),
        "v2_output_hashes": v2_hashes, "v2_pair_details": _v2_pair_details(),
        "pre_fix_machine_difference_classification": pre,
        "code_evidence": {
            "pre_fix_new_route_retained_qout": True,
            "pre_fix_new_route_used_unmasked_qualified_or_recovered_candidates": True,
            "pre_fix_current_route_baseline_added_qin": True,
            "current_route_baseline_uses_qin": False,
            "new_route_uses_shared_exact_mask_domains": True,
            "gcritical_includes_new_route_operations": False,
            "gload_includes_new_route_operations": False,
            "gshare_includes_new_route_operations": False,
        },
        "post_fix_static_summary": post_summary,
        "before_after_route_scores": before_after,
        "post_fix_records": post,
    }
    path = target / "scope_diagnostic.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (target / "validation.json").write_text(json.dumps({
        "post_fix_all_finite": post_summary["finite_scores"] == post_summary["scored_records"],
        "post_fix_all_masks_valid": post_summary["mask_valid"] == post_summary["records"],
        "post_fix_all_scored_domains_match_masks": post_summary["score_mask_exact"] == post_summary["scored_records"],
        "scope_diagnostic_sha256": _hash(path),
    }, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    run_scope_diagnostic(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
