"""Analyze Phase-5J raw JSONL records without pooling unlike-sized instances.

The script is solver-free. It reads ``raw/*.jsonl`` produced by the formal
runner, verifies the protocol hash carried by each run, and emits descriptive
and paired statistics. Missing, failed, timed-out, UNKNOWN, and
validation-failed runs remain visible instead of being silently dropped.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    from scipy.stats import rankdata, wilcoxon
except Exception:  # pragma: no cover - descriptive output still works
    rankdata = None
    wilcoxon = None


HERE = Path(__file__).resolve().parent
# The resumable formal runner currently stores its JSONL ledger under
# ``results/`` while older probes used ``raw/``. Read both locations so the
# statistics pass cannot silently report zero rows after a completed run.
RAW_DIRS = (HERE / "raw", HERE / "results")
RESULTS = HERE / "results"
# Auxiliary sensitivity ledgers are intentionally excluded from the frozen
# 772-row aggregation.  They are read explicitly by the final-report builder.
AUXILIARY_JSONL_PREFIXES = ("a_milp_hardcutoff", "formal_runs_hardcutoff")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            rows.append({
                "group": path.stem.split("_", 1)[0].upper(),
                "status": "MALFORMED_RECORD",
                "source_file": str(path),
                "source_line": line_no,
                "parse_error": str(exc),
            })
    return rows


def all_records() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for raw_dir in RAW_DIRS:
        for path in sorted(raw_dir.glob("*.jsonl")):
            if path.name.startswith(AUXILIARY_JSONL_PREFIXES):
                continue
            if path in seen:
                continue
            seen.add(path)
            for row in read_jsonl(path):
                item = dict(row)
                item.setdefault("group", path.stem.split("_", 1)[0].upper())
                rows.append(item)
    return rows


def _value(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def algorithm_name(row: dict[str, Any]) -> str:
    return str(_value(row, "algorithm", "configuration", "method") or "UNKNOWN_ALGORITHM")


def instance_name(row: dict[str, Any]) -> str:
    return str(_value(row, "instance_id", "case_id", "instance") or "UNKNOWN_INSTANCE")


def cmax_value(row: dict[str, Any]) -> Any:
    return _value(row, "makespan", "cmax", "Cmax")


def recovery_value(row: dict[str, Any]) -> Any:
    return _value(row, "recovery_count", "recoveries", "actual_recovery_count")


def actual_time(row: dict[str, Any]) -> Any:
    return _value(row, "actual_time_s", "runtime_s", "wall_time_s", "elapsed_s")


def budget_value(row: dict[str, Any]) -> int:
    """Read B from an explicit field or the formal ``..._B<k>`` case ID."""
    raw = _value(row, "budget", "recovery_limit")
    if raw is None:
        case = str(_value(row, "case_id", "instance_id") or "")
        if "_B" in case:
            raw = case.rsplit("_B", 1)[-1]
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def budget_case_key(row: dict[str, Any]) -> str:
    case = str(_value(row, "case_id", "instance_id") or "UNKNOWN_CASE")
    suffix = case.rsplit("_B", 1)
    if len(suffix) == 2:
        try:
            int(suffix[1])
        except ValueError:
            pass
        else:
            return suffix[0]
    return case


def status_bucket(row: dict[str, Any]) -> str:
    """Normalize heterogeneous solver/run statuses for failure accounting."""
    raw = str(_value(row, "status", "solver_status_name", "repair_status") or "").upper()
    stage_text = " ".join(
        str(row.get(key) or "").upper()
        for key in ("stage1_status", "stage2_status", "solver_status_name")
    )
    timeout_flag = any(bool(row.get(key)) for key in (
        "hit_time_limit", "timed_out", "timeout", "is_timeout",
    ))
    # HiGHS/Scipy reports time/iteration limits as status code 1 rather than
    # a literal TIME_LIMIT; CP-SAT often returns FEASIBLE exactly at its cap.
    inferred_cap = False
    try:
        limit = float(_value(row, "time_limit_s", "time_budget_s") or 0.0)
        elapsed = float(actual_time(row) or 0.0)
        inferred_cap = limit > 0.0 and elapsed >= 0.99 * limit
    except (TypeError, ValueError):
        inferred_cap = False
    if (
        timeout_flag
        or any(token in raw for token in ("TIME_LIMIT", "TIMED_OUT", "TIMEOUT"))
        or "TIME_LIMIT" in stage_text
        or "SCIPY_STATUS_1" in stage_text
        or (inferred_cap and raw in {"UNKNOWN", "FEASIBLE"})
    ):
        return "TIMEOUT"
    if "UNKNOWN" in raw:
        return "UNKNOWN"
    if raw in {"INFEASIBLE", "NO_SOLUTION", "FAILED", "FAILURE", "ERROR", "EXCEPTION"}:
        return "FAILURE"
    if raw in {"OPTIMAL", "FEASIBLE", "SAT", "SUCCESS"}:
        return raw
    if not raw:
        return "MISSING_STATUS"
    if raw in {"MALFORMED_RECORD", "PARSE_ERROR"}:
        return "FAILURE"
    return raw


def valid(row: dict[str, Any]) -> bool:
    validation = _value(row, "validation_ok", "independent_validation_ok")
    return bool(validation) and cmax_value(row) is not None


def proven(row: dict[str, Any]) -> bool:
    solution_status = row.get("solution_status") or {}
    if not isinstance(solution_status, dict):
        solution_status = {}
    makespan_proof = solution_status.get("makespan_optimal", row.get("makespan_optimal"))
    recovery_proof = solution_status.get("recovery_count_optimal", row.get("recovery_count_optimal"))
    # The formal protocol requires both lexicographic stages to be explicitly
    # proven.  A bare ``status=OPTIMAL`` or an unqualified legacy
    # ``proven_optimal`` flag is not enough to promote a result to global proof.
    return bool(
        status_bucket(row) == "OPTIMAL"
        and makespan_proof is True
        and recovery_proof is True
    )


def nums(rows: Iterable[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = cmax_value(row) if key in {"makespan", "cmax"} else (
            recovery_value(row) if key == "recovery_count" else (
                actual_time(row) if key in {"actual_time_s", "runtime_s"} else row.get(key)
            )
        )
        try:
            if value is not None:
                values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def bootstrap(values: list[float], *, seed: int = 20261030, reps: int = 10000) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    means = [
        statistics.mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(reps)
    ]
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "ci_low": quantile(means, 0.025),
        "ci_high": quantile(means, 0.975),
    }


def sign_counts(values: list[float]) -> dict[str, int]:
    return {
        "wins_negative": sum(value < 0 for value in values),
        "ties_zero": sum(value == 0 for value in values),
        "losses_positive": sum(value > 0 for value in values),
    }


def paired_rank_biserial(values: list[float]) -> float | None:
    """Rank-biserial effect for ``other - baseline`` paired deltas.

    Positive values mean the comparison has a larger Cmax (worse than the
    baseline); negative values favour the comparison. The returned value is
    positive when the comparison tends to be worse and negative when it tends
    to improve Cmax. Zero deltas are omitted as in Wilcoxon.
    """
    nonzero = [float(value) for value in values if float(value) != 0.0]
    if not nonzero:
        return None
    if rankdata is not None:
        ranks = [float(item) for item in rankdata([abs(value) for value in nonzero], method="average")]
    else:
        ordered = sorted((abs(value), index) for index, value in enumerate(nonzero))
        ranks = [0.0] * len(nonzero)
        pos = 0
        while pos < len(ordered):
            end = pos + 1
            while end < len(ordered) and ordered[end][0] == ordered[pos][0]:
                end += 1
            rank = (pos + 1 + end) / 2.0
            for _, index in ordered[pos:end]:
                ranks[index] = rank
            pos = end
    positive = sum(rank for value, rank in zip(nonzero, ranks) if value > 0)
    negative = sum(rank for value, rank in zip(nonzero, ranks) if value < 0)
    denominator = positive + negative
    return (positive - negative) / denominator if denominator else None


def holm_adjust(pvalues: list[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values, retaining ``None`` positions."""
    valid_items = sorted(
        ((index, float(value)) for index, value in enumerate(pvalues) if value is not None),
        key=lambda pair: pair[1],
    )
    adjusted: list[float | None] = [None] * len(pvalues)
    previous = 0.0
    count = len(valid_items)
    for rank, (index, value) in enumerate(valid_items):
        corrected = min(1.0, max(previous, (count - rank) * value))
        adjusted[index] = corrected
        previous = corrected
    return adjusted


def _wilcoxon(values: list[float]) -> tuple[float | None, float | None]:
    if wilcoxon is None or not values or all(value == 0 for value in values):
        return None, None
    try:
        result = wilcoxon(values, zero_method="wilcox", alternative="two-sided")
        return float(result.statistic), float(result.pvalue)
    except Exception:
        return None, None


def _protocol_file() -> tuple[Path | None, dict[str, Any] | None, str | None]:
    for candidate in (HERE / "protocol.json", HERE / "protocol_candidate.json"):
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        material = dict(payload)
        material.pop("protocol_hash", None)
        canonical = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return candidate, payload, hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return None, None, None


def protocol_status(row: dict[str, Any], expected_hash: str | None) -> str:
    supplied = row.get("protocol_hash")
    if expected_hash is None:
        return "NOT_CHECKED"
    if supplied is None or supplied == "":
        return "MISSING"
    return "MATCH" if str(supplied) == expected_hash else "MISMATCH"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = dict(row)
            for key, value in output.items():
                if isinstance(value, (dict, list, tuple)):
                    output[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
            writer.writerow(output)


def summarize_status(rows: list[dict[str, Any]], expected_hash: str | None) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(
            str(row.get("group", "UNKNOWN")),
            instance_name(row),
            algorithm_name(row),
            status_bucket(row),
        )].append(row)
    output: list[dict[str, Any]] = []
    for (group, instance, algorithm, bucket), items in sorted(grouped.items()):
        output.append({
            "group": group,
            "instance_id": instance,
            "algorithm": algorithm,
            "status_bucket": bucket,
            "runs": len(items),
            "validation_failed_runs": sum(not valid(item) for item in items),
            "protocol_hash_missing_runs": sum(protocol_status(item, expected_hash) == "MISSING" for item in items),
            "protocol_hash_mismatch_runs": sum(protocol_status(item, expected_hash) == "MISMATCH" for item in items),
        })
    return output


def analyze_a(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(instance_name(row), algorithm_name(row))].append(row)
    output: list[dict[str, Any]] = []
    for (instance, algorithm), group in sorted(grouped.items()):
        feasible = [row for row in group if valid(row)]
        cmax = nums(feasible, "makespan")
        times = nums(group, "actual_time_s")
        gaps = nums([row for row in group if row.get("gap_to_bound") is not None], "gap_to_bound")
        m, sd = mean_sd(cmax)
        tm, tsd = mean_sd(times)
        statuses = Counter(status_bucket(row) for row in group)
        output.append({
            "instance_id": instance,
            "algorithm": algorithm,
            "runs": len(group),
            "feasible_runs": len(feasible),
            "feasible_rate": len(feasible) / len(group) if group else 0.0,
            "proven_optimal_runs": sum(proven(row) for row in group),
            "validation_failed_runs": sum(not valid(row) for row in group),
            "timeout_runs": statuses.get("TIMEOUT", 0),
            "unknown_runs": statuses.get("UNKNOWN", 0),
            "failure_runs": statuses.get("FAILURE", 0),
            "status_counts": dict(statuses),
            "cmax_mean": m,
            "cmax_sd": sd,
            "cmax_median": statistics.median(cmax) if cmax else None,
            "cmax_best": min(cmax) if cmax else None,
            "cmax_worst": max(cmax) if cmax else None,
            "recovery_mean": statistics.mean(nums(feasible, "recovery_count")) if feasible else None,
            "time_mean_s": tm,
            "time_sd_s": tsd,
            "gap_mean": statistics.mean(gaps) if gaps else None,
        })
    return output


def analyze_b(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(
            budget_case_key(row),
            str(_value(row, "route_mode", "variant") or "fixed_route"),
        )].append(row)
    output: list[dict[str, Any]] = []
    for (case, route_mode), group in sorted(grouped.items()):
        ordered = sorted(group, key=budget_value)
        b0 = next((row for row in ordered if budget_value(row) == 0 and valid(row)), None)
        b0_cmax = float(cmax_value(b0)) if b0 is not None else None
        previous: float | None = None
        previous_budget: int | None = None
        for row in ordered:
            budget = budget_value(row)
            current = float(cmax_value(row)) if valid(row) else None
            step = budget - previous_budget if previous_budget is not None else None
            output.append({
                "case_id": case,
                "source_case_id": _value(row, "case_id", "instance_id"),
                "route_mode": route_mode,
                "budget": budget,
                "budget_step_from_previous_valid": step,
                "status": row.get("status"),
                "status_bucket": status_bucket(row),
                "proof": proven(row),
                "validation_ok": valid(row),
                "cmax": current,
                "recovery_count": recovery_value(row),
                "gap_to_bound": row.get("gap_to_bound"),
                "b0_relative_improvement": (
                    (b0_cmax - current) / b0_cmax
                    if b0_cmax is not None and current is not None and b0_cmax else None
                ),
                "adjacent_delta_cmax": (
                    current - previous
                    if current is not None and previous is not None and step == 1
                    else None
                ),
            })
            if current is not None:
                previous = current
                previous_budget = budget
    return output


def analyze_d(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            continue
        keyed[(instance_name(row), seed, algorithm_name(row))] = row
    configs = sorted({algorithm_name(row) for row in rows})
    baseline = "KG-ALNS-V3" if "KG-ALNS-V3" in configs else next((name for name in configs if name.startswith("KG-ALNS")), None)
    if baseline is None:
        return []
    instances = sorted({instance_name(row) for row in rows})
    output: list[dict[str, Any]] = []
    for config in configs:
        if config == baseline:
            continue
        # Pair at (instance, seed), then collapse to one mean delta per
        # instance before inference. This prevents ten seeds from being
        # treated as ten independent problem instances.
        instance_deltas: dict[str, list[float]] = defaultdict(list)
        pair_missing = 0
        pair_invalid = 0
        for instance in instances:
            seeds = sorted({
                int(row.get("seed")) for row in rows
                if instance_name(row) == instance and str(row.get("seed", "")).lstrip("-").isdigit()
            })
            for seed in seeds:
                base = keyed.get((instance, seed, baseline))
                other = keyed.get((instance, seed, config))
                if base is None or other is None:
                    pair_missing += 1
                    continue
                if not valid(base) or not valid(other):
                    pair_invalid += 1
                    continue
                instance_deltas[instance].append(
                    float(cmax_value(other)) - float(cmax_value(base))
                )
        seed_deltas = [delta for values in instance_deltas.values() for delta in values]
        instance_means = [statistics.mean(values) for values in instance_deltas.values() if values]
        ci = bootstrap(instance_means)
        statistic, pvalue = _wilcoxon(instance_means)
        output.append({
            "comparison": f"{config}_minus_{baseline}",
            "baseline": baseline,
            "comparison_algorithm": config,
            "analysis_level": "instance_mean_delta",
            **ci,
            **sign_counts(instance_means),
            "paired_rank_biserial": paired_rank_biserial(instance_means),
            "n_instances": len(instance_means),
            "seed_pairs": len(seed_deltas),
            "seed_level_mean_delta": statistics.mean(seed_deltas) if seed_deltas else None,
            "seed_level_median_delta": statistics.median(seed_deltas) if seed_deltas else None,
            "wilcoxon_statistic": statistic,
            "wilcoxon_pvalue_raw": pvalue,
            "pair_missing_runs": pair_missing,
            "pair_invalid_runs": pair_invalid,
            "note": (
                "paired by instance and seed, then inferred on instance means; "
                "delta=other-baseline; positive rank-biserial means comparison "
                "tends to have larger Cmax"
            ),
        })
    adjusted = holm_adjust([row.get("wilcoxon_pvalue_raw") for row in output])
    for row, corrected in zip(output, adjusted):
        row["wilcoxon_pvalue_holm"] = corrected
        row["holm_significant_alpha_0_05"] = bool(corrected is not None and corrected < 0.05)
    return output


def main() -> None:
    records = all_records()
    RESULTS.mkdir(parents=True, exist_ok=True)
    protocol_path, protocol_payload, expected_hash = _protocol_file()
    if expected_hash is not None:
        # Do not mix records from a different protocol into formal estimates.
        # They remain in status_summary.csv for audit, but only exact hash
        # matches are eligible for A/B/D aggregation.
        analysis_records = [
            row for row in records if protocol_status(row, expected_hash) == "MATCH"
        ]
    else:
        analysis_records = list(records)
    a = analyze_a([row for row in analysis_records if str(row.get("group")).upper() == "A"])
    b = analyze_b([row for row in analysis_records if str(row.get("group")).upper() == "B"])
    d = analyze_d([row for row in analysis_records if str(row.get("group")).upper() == "D"])
    status = summarize_status(records, expected_hash)
    write_csv(RESULTS / "a_instance_summary.csv", a)
    write_csv(RESULTS / "b_budget_summary.csv", b)
    write_csv(RESULTS / "d_paired_summary.csv", d)
    write_csv(RESULTS / "status_summary.csv", status)
    protocol_states = Counter(protocol_status(row, expected_hash) for row in records)
    status_states = Counter(status_bucket(row) for row in records)
    (RESULTS / "analysis_meta.json").write_text(
        json.dumps({
            "records_read": len(records),
            "records_used_for_aggregation": len(analysis_records),
            "records_excluded_protocol": len(records) - len(analysis_records),
            "a_rows": len(a),
            "b_rows": len(b),
            "d_comparisons": len(d),
            "status_counts": dict(status_states),
            "protocol_file": str(protocol_path) if protocol_path else None,
            "protocol_frozen": protocol_payload.get("frozen") if protocol_payload else None,
            "protocol_hash_expected": expected_hash,
            "protocol_hash_states": dict(protocol_states),
            "protocol_hash_valid_for_aggregation": (
                bool(records)
                and expected_hash is not None
                and protocol_states.get("MISSING", 0) == 0
                and protocol_states.get("MISMATCH", 0) == 0
            ),
            "protocol_hash_check_state": (
                "NO_RECORDS" if not records else (
                    "PASS" if expected_hash is not None
                    and protocol_states.get("MISSING", 0) == 0
                    and protocol_states.get("MISMATCH", 0) == 0
                    else "FAIL"
                )
            ),
            "multiple_comparison_adjustment": "Holm step-down correction over available D Wilcoxon p-values.",
            "effect_size": "paired rank-biserial on nonzero instance-mean Cmax deltas; positive means comparison worse.",
            "D_inference_unit": "one mean paired delta per instance; seeds are descriptive replicates only",
            "raw_cmax_pooling": "forbidden",
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"records_read": len(records), "a": len(a), "b": len(b), "d": len(d), "status": len(status)}))


if __name__ == "__main__":
    main()
