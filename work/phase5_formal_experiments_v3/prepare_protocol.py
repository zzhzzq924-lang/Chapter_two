"""Prepare the Phase-5J protocol candidate and experiment matrix.

This utility only reads the frozen Phase-5E indexes and writes planning
artifacts.  It never invokes a solver or starts an experiment.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "phase5_formal_experiments_v3"
FORMAL = ROOT / "work" / "phase5_formal_experiments"

KG_SEEDS = tuple(range(101, 111))
EXACT_SEED = 0
BUDGET_SEED = 1001

# Deterministic structural coverage rule for the A-group Hurink sample:
# one 10-job and one 15-job instance from each e/r/v family, in benchmark
# identity order.  The full ten-instance set remains in B-group.
HURINK_A = (
    ("la01", "rdata", "B3"),
    ("la02", "vdata", "B3"),
    ("la03", "edata", "B3"),
    ("la06", "edata", "B3"),
    ("la07", "rdata", "B3"),
    ("la08", "vdata", "B3"),
)

KIM_IDS = (1, 2, 3, 4, 5, 6)
KIM_A = tuple(f"KIM{index:02d}_SHARED_B3_SHARED" for index in KIM_IDS)

D_CONFIGS = (
    {
        "name": "KG-ALNS-V3",
        "enabled_operators": "all_six",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Ordinary-ALNS-V3",
        "enabled_operators": "random,critical_path,bottleneck_machine",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Random-ALNS-V3",
        "enabled_operators": "random",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        # Keep association analysis enabled: Random-ALNS differs from full
        # V3 only by its operator set.  The random operator does not consume
        # scores, but retaining the stage makes the comparison auditable.
        "knowledge_analysis": "on",
    },
    {
        "name": "Abl-NoKnowledge-V3",
        "enabled_operators": "random",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "off",
    },
    {
        "name": "Abl-FixedWeights-V3",
        "enabled_operators": "all_six",
        "adaptive_weights": False,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Abl-NoCriticalPath-V3",
        "enabled_operators": "all_except_critical_path",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Abl-NoBottleneck-V3",
        "enabled_operators": "all_except_bottleneck_machine",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Abl-NoQualificationSharing-V3",
        "enabled_operators": "all_except_qualification_shared",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
    {
        "name": "Abl-NoRecoveryBudget-V3",
        "enabled_operators": "all_except_recovery_budget",
        "adaptive_weights": True,
        "repair_scope_mode": "knowledge_scoped_repair",
        "adaptive_reward_mode": "informative_reward",
        "knowledge_analysis": "on",
    },
)


def read_index(name: str) -> list[dict]:
    return json.loads((FORMAL / name).read_text(encoding="utf-8"))


def index_by_id(name: str) -> dict[str, dict]:
    return {row["instance_id"]: row for row in read_index(name)}


def existing_e2_file(kim: int, variant: str) -> str:
    return f"instances/e2/kim{kim:02d}_{variant}.json"


def make_protocol() -> dict:
    return {
        "schema_version": "phase5j-v3-candidate-1",
        "frozen": False,
        "status": "PENDING_MILP_VALIDATION_AND_TIMING_PILOT",
        "purpose": "MILP/CP-SAT/KG-ALNS-V3 A/B/D formal experiments",
        "solver_policy": {
            "milp_backend": "HiGHS-or-approved-open-source",
            "cp_sat_workers": 1,
            "alns_workers": 1,
            "proof_policy": (
                "OPTIMAL requires makespan_optimal and recovery_count_optimal; "
                "FEASIBLE/UNKNOWN are never promoted to global optimum"
            ),
        },
        "timing_policy": {
            "pilot_required": True,
            "pilot_instances": [
                "KIM01_SHARED_B3_SHARED",
                "KIM03_SHARED_B3_SHARED",
                "E1_HURINK_RDATA_LA01_B3",
                "E1_HURINK_EDATA_LA06_B3",
            ],
            "final_time_limits_s": None,
            "note": (
                "Run a fixed, outcome-blind timing pilot before freezing. "
                "Do not silently reuse the Phase-5E 30/8-second budgets."
            ),
        },
        "randomness": {
            "kg_alns_seeds": list(KG_SEEDS),
            "exact_solver_seed": EXACT_SEED,
            "budget_seed": BUDGET_SEED,
            "selection_rule": "benchmark identity and structural coverage fixed before outcomes",
        },
        "groups": {
            "A": {
                "algorithms": ["MILP", "CP-SAT", "KG-ALNS-V3"],
                "kim_instances": list(KIM_A),
                "hurink_representatives": [
                    {"name": name, "family": family, "budget": 3}
                    for name, family, _budget in HURINK_A
                ],
                "exact_runs_per_instance": 1,
                "kg_runs_per_instance": len(KG_SEEDS),
            },
            "B": {
                "hurink_budgets": [0, 1, 2, 3],
                "hurink_instances": "all ten frozen E1 cases",
                "kim_ids": list(KIM_IDS),
                "kim_route_modes": ["fixed_route", "all_routes"],
                "kim_budgets": [0, 1, 3, 5],
                "algorithm": "CP-SAT",
                "exact_runs_per_case": 1,
            },
            "D": {
                "kim_ids": list(KIM_IDS),
                "configs": [item["name"] for item in D_CONFIGS],
                "seeds": list(KG_SEEDS),
                "runs": len(KIM_IDS) * len(D_CONFIGS) * len(KG_SEEDS),
                "same_initial_and_protocol": True,
            },
        },
        "statistics_policy": {
            "stratify_by_instance": True,
            "report_raw_cmax_across_instances": False,
            "paired_ci": "bootstrap_95_percent",
            "paired_test": "Wilcoxon_or_exact_permutation_when_defined",
            "multiple_comparison": "Holm_correction",
            "effect_sizes": ["paired_mean_delta", "paired_median_delta", "rank_biserial_or_cliffs_delta"],
            "budget_metrics": ["cmax", "recovery_count", "b0_relative_improvement", "adjacent_marginal_improvement"],
        },
    }


def row(**kwargs) -> dict:
    return kwargs


def make_matrix() -> list[dict]:
    e1 = index_by_id("e1_instance_index.json")
    e4a = index_by_id("e4a_instance_index.json")
    e4b = index_by_id("e4b_instance_index.json")
    rows: list[dict] = []

    # A: six Kim B3 + six Hurink structural representatives.
    a_cases = []
    for instance_id in KIM_A:
        info = e4a.get(instance_id) or e4b.get(instance_id)
        if info is None:
            # Fall back to the E3 frozen index for a Kim instance that was not
            # part of either old E4 subset.
            for candidate in read_index("e3_instance_index.json"):
                if candidate["instance_id"] == instance_id:
                    info = candidate
                    break
        a_cases.append((instance_id, info, "Kim", "shared_B3"))
    for name, family, budget in HURINK_A:
        instance_id = f"E1_HURINK_{family.upper()}_{name.upper()}_{budget}"
        a_cases.append((instance_id, e1.get(instance_id), "Hurink", family))
    for instance_id, info, source, variant in a_cases:
        instance_file = info["instance_file"] if info else ""
        for method in ("MILP", "CP-SAT"):
            rows.append(row(
                group="A", case_id=instance_id, source=source,
                instance_file=instance_file, variant=variant,
                configuration=method, seed=EXACT_SEED,
                reuse_status=("new_milp" if method == "MILP" else "recheck_or_reuse"),
                time_limit_s="PILOT_FREEZE", workers=1,
            ))
        for seed in KG_SEEDS:
            rows.append(row(
                group="A", case_id=instance_id, source=source,
                instance_file=instance_file, variant=variant,
                configuration="KG-ALNS-V3", seed=seed,
                reuse_status="rerun_required", time_limit_s="PILOT_FREEZE",
                workers=1,
            ))

    # B: all E1 rows, plus a complete Kim fixed/all-route × budget grid.
    for instance_id, info in sorted(e1.items()):
        if not instance_id.endswith(tuple(f"_B{b}" for b in range(4))):
            continue
        rows.append(row(
            group="B", case_id=instance_id, source="Hurink",
            instance_file=info["instance_file"], variant="fixed_route",
            configuration="CP-SAT", seed=BUDGET_SEED,
            reuse_status="historical_reuse_candidate", time_limit_s="existing_E1_or_refreeze",
            workers=1,
        ))
    for kim in KIM_IDS:
        for route_mode in ("fixed_route", "all_routes"):
            for budget in (0, 1, 3, 5):
                variant = "A" if route_mode == "fixed_route" and budget == 0 else None
                if route_mode == "all_routes" and budget == 0:
                    variant = "B"
                if route_mode == "fixed_route" and budget == 3:
                    variant = "C"
                if route_mode == "all_routes" and budget == 3:
                    variant = "D"
                if variant is not None:
                    file = existing_e2_file(kim, variant)
                    reuse = "historical_reuse_candidate"
                else:
                    file = "instances/B/kim%02d_%s_B%d.json" % (
                        kim, route_mode, budget
                    )
                    reuse = "new_case_required"
                rows.append(row(
                    group="B", case_id=f"KIM{kim:02d}_{route_mode}_B{budget}",
                    source="Kim", instance_file=file, variant=route_mode,
                    configuration="CP-SAT", seed=BUDGET_SEED,
                    reuse_status=reuse, time_limit_s="PILOT_FREEZE",
                    workers=1,
                ))

    # D: six Kim × nine configurations × ten fixed seeds.
    for kim in KIM_IDS:
        case_id = f"KIM{kim:02d}_SHARED_B3_SHARED"
        for config in D_CONFIGS:
            for seed in KG_SEEDS:
                rows.append(row(
                    group="D", case_id=case_id, source="Kim",
                    instance_file=f"instances/D/kim{kim:02d}_B3.json",
                    variant="shared_B3", configuration=config["name"],
                    seed=seed, reuse_status="rerun_required",
                    time_limit_s="PILOT_FREEZE", workers=1,
                    knowledge_analysis=config["knowledge_analysis"],
                    enabled_operators=config["enabled_operators"],
                    adaptive_weights=config["adaptive_weights"],
                    repair_scope_mode=config["repair_scope_mode"],
                    adaptive_reward_mode=config["adaptive_reward_mode"],
                ))
    return rows


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def protocol_hash(payload: dict) -> str:
    """Stable SHA-256 over canonical protocol content.

    ``protocol_hash`` is omitted from the material so the value can be stored
    in the protocol itself without recursive hashing.  Every run record must
    copy this exact value; the statistics pass verifies it before aggregation.
    """
    material = dict(payload)
    material.pop("protocol_hash", None)
    canonical = json.dumps(
        material, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for item in rows:
        for key in item:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = make_protocol()
    protocol["protocol_hash"] = protocol_hash(protocol)
    matrix = make_matrix()
    for item in matrix:
        item["protocol_hash"] = protocol["protocol_hash"]
    write_json(OUT / "protocol_candidate.json", protocol)
    write_json(OUT / "d_configuration_catalog.json", list(D_CONFIGS))
    write_csv(OUT / "experiment_matrix_candidate.csv", matrix)
    counts = {}
    for group in ("A", "B", "D"):
        counts[group] = sum(item["group"] == group for item in matrix)
    write_json(OUT / "matrix_counts.json", {
        "counts": counts,
        "total_rows": len(matrix),
        "A_runs": 12 * 2 + 12 * len(KG_SEEDS),
        "B_runs": 40 + 6 * 2 * 4,
        "D_runs": 6 * len(D_CONFIGS) * len(KG_SEEDS),
        "note": "Planning rows only; no solver was invoked.",
    })
    write_json(OUT / "resource_estimate.json", {
        "status": "provisional_until_timing_pilot",
        "counts": {"A": 144, "B": 88, "D": 540, "total_matrix_rows": 772},
        "historical_reference_only": {
            "E1_CP_SAT": "60 s for 10-job / 120 s for 15-job cases",
            "E4a_ALNS": "30 s end-to-end",
            "E4b_ALNS": "8 s end-to-end",
        },
        "not_final_estimates": {
            "A_if_30s_cap": 144 * 30,
            "B_if_60s_cap": 88 * 60,
            "D_if_30s_cap": 540 * 30,
        },
        "policy": (
            "Run the listed fixed pilot cases with MILP, CP-SAT and KG-V3; "
            "then freeze one common per-size end-to-end cap before any formal run. "
            "The provisional arithmetic above must not be reported as completed runtime."
        ),
    })
    write_json(OUT / "statistics_schema.json", {
        "required_run_fields": [
            "run_id", "group", "instance_id", "instance_hash", "algorithm",
            "algorithm_version", "seed", "protocol_hash", "workers",
            "time_limit_s", "actual_time_s", "status", "solver_status_name",
            "stage1_status", "stage2_status", "makespan", "recovery_count",
            "makespan_bound", "gap_to_bound", "makespan_optimal",
            "recovery_count_optimal", "validation_ok", "violations",
        ],
        "protocol_hash_rule": (
            "SHA-256 over canonical protocol JSON with protocol_hash omitted; "
            "every run must match exactly"
        ),
        "aggregation_rules": {
            "A": "report per instance; exact solvers one row, KG seed distribution; never pool raw Cmax across instances",
            "B": "within instance and route_mode, order by budget and compute adjacent Cmax deltas",
            "D": "pair by (instance_id, seed); report mean/SD/median/best, wins/ties/losses, bootstrap CI, Wilcoxon/permutation where defined",
        },
        "proof_rule": "only OPTIMAL with both objective-stage proof flags counts as lexicographic optimum",
        "missing_status_is_not_optimal": True,
    })
    print(json.dumps({"matrix_rows": len(matrix), "counts": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
