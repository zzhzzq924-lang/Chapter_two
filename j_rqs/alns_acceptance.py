"""Lexicographic-safe simulated-annealing acceptance for KG-ALNS."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .recovery_model import RecoverySolution


def lexicographic_key(solution: RecoverySolution) -> tuple[int, int]:
    if (solution.reported_makespan is None
            or solution.reported_recovery_count is None):
        raise ValueError("solution must report makespan and recovery count")
    return int(solution.reported_makespan), int(solution.reported_recovery_count)


def strictly_better(candidate: RecoverySolution,
                    incumbent: RecoverySolution) -> bool:
    return lexicographic_key(candidate) < lexicographic_key(incumbent)


@dataclass(frozen=True, slots=True)
class AcceptanceDecision:
    accepted: bool
    probability: float
    reason: str
    delta_cmax: int
    delta_recovery_count: int
    temperature_cmax: float
    temperature_recovery: float


def accept_candidate(
    candidate: RecoverySolution,
    current: RecoverySolution,
    *,
    temperature_cmax: float,
    temperature_recovery: float,
    rng: random.Random,
    accept_equal: bool = True,
) -> AcceptanceDecision:
    cand = lexicographic_key(candidate)
    curr = lexicographic_key(current)
    delta_cmax = cand[0] - curr[0]
    delta_count = cand[1] - curr[1]
    t_cmax = max(float(temperature_cmax), 1e-12)
    t_count = max(float(temperature_recovery), 1e-12)

    if cand < curr:
        return AcceptanceDecision(
            True, 1.0, "STRICT_LEX_IMPROVEMENT", delta_cmax, delta_count,
            t_cmax, t_count,
        )
    if cand == curr:
        probability = 1.0 if accept_equal else 0.0
        return AcceptanceDecision(
            probability >= rng.random(),
            probability,
            "EQUAL_LEX_SOLUTION" if accept_equal else "EQUAL_REJECTED",
            delta_cmax, delta_count, t_cmax, t_count,
        )
    if delta_cmax > 0:
        # Cmax is strictly worse: count is never mixed into this probability.
        probability = math.exp(-float(delta_cmax) / t_cmax)
        reason = "WORSE_CMAX_SA"
    else:
        # Cmax identical and only recovery count is worse.
        probability = math.exp(-float(delta_count) / t_count)
        reason = "WORSE_RECOVERY_COUNT_SA"
    accepted = rng.random() < probability
    return AcceptanceDecision(
        accepted, probability, reason if accepted else reason + "_REJECTED",
        delta_cmax, delta_count, t_cmax, t_count,
    )


def cool_temperature(
    temperature: float, cooling_rate: float, minimum_temperature: float
) -> float:
    if not (0.0 < cooling_rate <= 1.0):
        raise ValueError("cooling_rate must be in (0,1]")
    return max(float(minimum_temperature),
               float(temperature) * float(cooling_rate))
