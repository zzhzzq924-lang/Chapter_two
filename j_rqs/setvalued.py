"""Value-set-function analysis for qualification decisions.

Definitions used throughout M3
------------------------------
Let ``Q`` be the set of usable capability pairs ``(recipe, machine)`` with
``machine in Q_recipe`` (i.e. physically compatible and not yet eligible).  For a
subset ``A subset Q`` define

    ``Cmax(A)``  = optimal makespan when exactly the capabilities in ``A`` are open
                   (eligibility is ``E union A``), with no further qualification
                   freedom;
    ``G(A)``     = ``Cmax(empty) - Cmax(A)``  (the *gain* of opening ``A``).

``A`` is called **affordable** when ``cost(A) = sum of c over A`` is at most the budget.
All the classical set-function notions are then applied to ``G`` restricted to
affordable subsets:

* **monotone**: ``A subset B`` implies ``G(A) <= G(B)``;
* **submodular** (diminishing returns): ``G(A+e) - G(A) >= G(B+e) - G(B)`` for
  ``A subset B`` and ``e not in B``.  A violation is **complementarity**;
* **supermodular** is the reverse inequality; a violation of that is
  **substitutability**.

Empirically ``Cmax(A)`` is obtained from the CP-SAT model with the capability set
forced, which reduces the model to a fixed-eligibility IPPS instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Mapping, Sequence

from .cpsat_solver import Scenario, SolverConfig, build_and_solve
from .model import IppsInstance


def usable_pairs(instance: IppsInstance) -> tuple[tuple[str, int], ...]:
    """Capability pairs that can actually be used by at least one operation option."""
    pairs = set()
    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                for machine_id in op.machines:
                    if machine_id in instance.capability.qualifiable_costs(op.recipe_id):
                        pairs.add((op.recipe_id, machine_id))
    return tuple(sorted(pairs))


def pair_cost(instance: IppsInstance, pair: tuple[str, int]) -> int:
    return int(instance.qualification_cost(pair[0], pair[1]))


def subset_cost(instance: IppsInstance, subset: Iterable[tuple[str, int]]) -> int:
    return sum(pair_cost(instance, pair) for pair in subset)


@dataclass(frozen=True)
class CapabilityValueTable:
    instance_id: str
    pairs: tuple[tuple[str, int], ...]
    costs: tuple[int, ...]
    budget: int
    cmax: Mapping[frozenset, int | None]  # None -> infeasible
    base_cmax: int | None

    def gain(self, subset: frozenset) -> int | None:
        if self.base_cmax is None:
            return None
        value = self.cmax.get(subset)
        if value is None:
            return None
        return self.base_cmax - value

    def affordable(self, subset: frozenset) -> bool:
        return sum(
            cost for pair, cost in zip(self.pairs, self.costs) if pair in subset
        ) <= self.budget

    def all_subsets(self) -> list[frozenset]:
        result = [frozenset()]
        for size in range(1, len(self.pairs) + 1):
            for combo in combinations(self.pairs, size):
                result.append(frozenset(combo))
        return result


def build_value_table(
    instance: IppsInstance,
    config: SolverConfig | None = None,
    max_pairs: int = 12,
) -> CapabilityValueTable:
    """Evaluate ``Cmax`` for every subset of the usable capability pairs."""
    config = config or SolverConfig(workers=1, random_seed=0)
    pairs = usable_pairs(instance)
    if len(pairs) > max_pairs:
        raise ValueError(
            f"{instance.instance_id}: {len(pairs)} usable capability pairs exceed the "
            f"lattice limit of {max_pairs}"
        )
    costs = tuple(pair_cost(instance, pair) for pair in pairs)
    table: dict[frozenset, int | None] = {}
    subsets = [frozenset()]
    for size in range(1, len(pairs) + 1):
        subsets.extend(frozenset(combo) for combo in combinations(pairs, size))
    for subset in subsets:
        scenario = Scenario(forced_capabilities=subset, available_capabilities=subset)
        budget = max(subset_cost(instance, subset), 0)
        probe = _with_budget(instance, budget)
        outcome = build_and_solve(probe, config, scenario)
        if outcome.status == "OPTIMAL":
            table[subset] = outcome.objective
        else:
            table[subset] = None
    base = table[frozenset()]
    return CapabilityValueTable(
        instance_id=instance.instance_id,
        pairs=pairs,
        costs=costs,
        budget=instance.budget,
        cmax=table,
        base_cmax=base,
    )


def _with_budget(instance: IppsInstance, budget: int) -> IppsInstance:
    from .generator import with_budget

    return with_budget(instance, budget)


@dataclass(frozen=True)
class SetFunctionReport:
    instance_id: str
    pair_count: int
    feasible_subsets: int
    total_subsets: int
    monotonicity_violations: int
    submodularity_violations: int
    substitutability_violations: int
    complementarity_witness: tuple | None
    substitutability_witness: tuple | None
    modular_pairs: int
    interacting_pairs: int


def analyse_set_function(
    instance: IppsInstance,
    config: SolverConfig | None = None,
    max_pairs: int = 12,
) -> SetFunctionReport:
    """Exhaustively test monotonicity, submodularity and substitutability."""
    table = build_value_table(instance, config, max_pairs)
    pairs = table.pairs
    subsets = table.all_subsets()
    feasible = [
        s for s in subsets
        if table.gain(s) is not None and table.affordable(s)
    ]
    gain = {s: table.gain(s) for s in feasible}

    monotonicity = 0
    for a in feasible:
        for b in feasible:
            if a < b and gain[a] > gain[b]:
                monotonicity += 1

    submod = 0
    sub_witness = None
    for a in feasible:
        for b in feasible:
            if not (a < b):
                continue
            for pair in pairs:
                if pair in b:
                    continue
                ab, bb = a | {pair}, b | {pair}
                if ab not in gain or bb not in gain:
                    continue
                delta_a = gain[ab] - gain[a]
                delta_b = gain[bb] - gain[b]
                if delta_a < delta_b:  # complementarity
                    submod += 1
                    if sub_witness is None:
                        sub_witness = (sorted(a), sorted(b), pair, delta_a, delta_b)

    substit = 0
    subst_witness = None
    for first, second in combinations(pairs, 2):
        a = frozenset({first})
        b = frozenset({second})
        ab = a | b
        if a not in gain or b not in gain or ab not in gain:
            continue
        interaction = gain[ab] - gain[a] - gain[b]
        if interaction < 0:
            substit += 1
            if subst_witness is None:
                subst_witness = (first, second, gain[a], gain[b], gain[ab], interaction)

    modular = 0
    interacting = 0
    for first, second in combinations(pairs, 2):
        a, b = frozenset({first}), frozenset({second})
        ab = a | b
        if a not in gain or b not in gain or ab not in gain:
            continue
        interaction = gain[ab] - gain[a] - gain[b]
        if interaction == 0:
            modular += 1
        else:
            interacting += 1

    return SetFunctionReport(
        instance_id=instance.instance_id,
        pair_count=len(pairs),
        feasible_subsets=len(feasible),
        total_subsets=len(subsets),
        monotonicity_violations=monotonicity,
        submodularity_violations=submod,
        substitutability_violations=substit,
        complementarity_witness=sub_witness,
        substitutability_witness=subst_witness,
        modular_pairs=modular,
        interacting_pairs=interacting,
    )
