"""Adaptive roulette-wheel operator selection for KG-ALNS."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(slots=True)
class OperatorCounters:
    uses: int = 0
    feasible: int = 0
    accepted: int = 0
    best_updates: int = 0
    reward: float = 0.0
    interval_uses: int = 0
    interval_reward: float = 0.0
    reward_types: dict[str, int] = field(default_factory=dict)


class AdaptiveOperatorSelector:
    """Weighted random selector with periodic reaction-factor updates."""

    def __init__(
        self,
        operators: tuple[str, ...],
        initial_weights: Mapping[str, float] | None = None,
        minimum_weight: float = 0.05,
        exploration_probability: float = 0.05,
    ) -> None:
        if not operators:
            raise ValueError("at least one operator must be enabled")
        if len(set(operators)) != len(operators):
            raise ValueError("duplicate operator names")
        self.operators = tuple(operators)
        weights = dict(initial_weights or {})
        self.weights = {}
        for operator in self.operators:
            weight = float(weights.get(operator, 1.0))
            if weight <= 0:
                raise ValueError(f"operator {operator}: weight must be positive")
            self.weights[operator] = weight
        self.minimum_weight = float(minimum_weight)
        if self.minimum_weight < 0:
            raise ValueError("minimum_weight must be non-negative")
        self.exploration_probability = float(exploration_probability)
        if not (0.0 <= self.exploration_probability <= 1.0):
            raise ValueError("exploration_probability must be in [0,1]")
        self.counters = {operator: OperatorCounters()
                         for operator in self.operators}

    def choose(self, rng: random.Random) -> str:
        if rng.random() < self.exploration_probability:
            return rng.choice(self.operators)
        effective = {
            operator: max(self.minimum_weight, self.weights[operator])
            for operator in self.operators
        }
        total = sum(effective.values())
        if total <= 0:
            return rng.choice(self.operators)
        draw = rng.random() * total
        cumulative = 0.0
        for operator in self.operators:
            cumulative += effective[operator]
            if draw <= cumulative:
                return operator
        return self.operators[-1]

    def record(
        self,
        operator: str,
        *,
        feasible: bool,
        accepted: bool,
        best_updated: bool,
        reward: float,
        reward_type: str = "",
    ) -> None:
        counters = self.counters[operator]
        counters.uses += 1
        counters.interval_uses += 1
        counters.feasible += int(feasible)
        counters.accepted += int(accepted)
        counters.best_updates += int(best_updated)
        counters.reward += float(reward)
        counters.interval_reward += float(reward)
        if reward_type:
            counters.reward_types[reward_type] = (
                counters.reward_types.get(reward_type, 0) + 1
            )

    def probabilities(self) -> dict[str, float]:
        """Return the actual roulette probabilities including exploration."""
        effective = {
            operator: max(self.minimum_weight, self.weights[operator])
            for operator in self.operators
        }
        total = sum(effective.values())
        if total <= 0:
            base = {operator: 1.0 / len(self.operators)
                    for operator in self.operators}
        else:
            base = {
                operator: effective[operator] / total
                for operator in self.operators
            }
        explore = self.exploration_probability / len(self.operators)
        return {
            operator: round(
                (1.0 - self.exploration_probability) * base[operator]
                + explore,
                6,
            )
            for operator in self.operators
        }

    def update_weights(
        self,
        reaction_factor: float,
        *,
        minimum_weight: float | None = None,
    ) -> tuple[dict, ...]:
        if not (0.0 <= reaction_factor <= 1.0):
            raise ValueError("reaction_factor must be in [0,1]")
        floor = self.minimum_weight if minimum_weight is None else minimum_weight
        if floor < 0:
            raise ValueError("minimum_weight must be non-negative")
        updates = []
        for operator in self.operators:
            counters = self.counters[operator]
            before = self.weights[operator]
            if counters.interval_uses > 0:
                observed = counters.interval_reward / counters.interval_uses
                after = (
                    (1.0 - reaction_factor) * before
                    + reaction_factor * observed
                )
                after = max(floor, after)
                self.weights[operator] = after
            else:
                observed = None
                after = max(floor, before)
                self.weights[operator] = after
            updates.append({
                "operator": operator,
                "uses_in_period": counters.interval_uses,
                "reward_in_period": round(counters.interval_reward, 6),
                "observed_mean_reward": (
                    round(observed, 6) if observed is not None else None
                ),
                "weight_before": round(before, 6),
                "weight_after": round(after, 6),
            })
        for operator in self.operators:
            self.counters[operator].interval_uses = 0
            self.counters[operator].interval_reward = 0.0
        return tuple(updates)

    def boost_underused(
        self, boost: float, *, minimum_usage: int = 1
    ) -> tuple[dict, ...]:
        if boost <= 0:
            return ()
        uses = [self.counters[o].uses for o in self.operators]
        mean_use = sum(uses) / len(uses)
        changed = []
        for operator in self.operators:
            if self.counters[operator].uses < max(minimum_usage, mean_use):
                before = self.weights[operator]
                self.weights[operator] += boost
                changed.append({
                    "operator": operator,
                    "uses": self.counters[operator].uses,
                    "weight_before": round(before, 6),
                    "weight_after": round(self.weights[operator], 6),
                })
        return tuple(changed)

    def snapshot(self) -> dict:
        return {
            "weights": {operator: round(self.weights[operator], 6)
                        for operator in self.operators},
            "counters": {
                operator: {
                    "uses": counters.uses,
                    "feasible": counters.feasible,
                    "accepted": counters.accepted,
                    "best_updates": counters.best_updates,
                    "cumulative_reward": round(counters.reward, 6),
                    "reward_types": dict(sorted(counters.reward_types.items())),
                    "frequency": (
                        round(counters.uses / sum(
                            self.counters[o].uses for o in self.operators
                        ), 6)
                        if sum(self.counters[o].uses for o in self.operators)
                        else 0.0
                    ),
                }
                for operator, counters in self.counters.items()
            },
            "selection_probabilities": self.probabilities(),
        }
