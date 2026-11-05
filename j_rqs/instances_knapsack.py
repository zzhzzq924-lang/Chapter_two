"""Parametric instance family used to settle the greedy claim in M3.

Construction (``knapsack_like_family(B)``)
------------------------------------------
Two independent single-operation jobs, one shared bottleneck machine ``M1`` and one
dedicated backup machine per job.  Job 1 needs a long operation on ``M1`` and can be
moved to ``M2`` at a qualifying cost of ``B``; job 2 needs a short operation on ``M1``
and can be moved to ``M3`` at a qualifying cost of 1.

With no capability open every operation is serialised on ``M1``, so
``Cmax(empty) = (B - 1) + 1 = B``.  Opening capability ``e1 = (rA, M2)`` moves job 1 off
``M1`` and leaves only job 2 there, so ``Cmax = 1`` and the gain is ``B - 1``.  Opening
``e2 = (rB, M3)`` leaves job 1 alone on ``M1``, so ``Cmax = B - 1`` and the gain is 1.

Therefore the capability-gain function is **modular** (additive) on every affordable
subset, and choosing capabilities is exactly a 0/1 knapsack with
``item e1 = (value B-1, weight B)`` and ``item e2 = (value 1, weight 1)``.

The value/weight ratios are ``(B-1)/B`` and ``1``, so ratio-greedy takes ``e2`` first,
cannot afford ``e1`` afterwards, and ends with gain 1 while the optimum has gain
``B - 1``.  The approximation ratio is ``1 / (B - 1)``, which tends to 0 -- i.e. plain
ratio-greedy has no constant worst-case guarantee.  Neither recipe sharing nor
alternative routes are involved.
"""

from __future__ import annotations

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route

TURNING_ONLY = ("TURNER", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)


def knapsack_like_family(big_time: int) -> IppsInstance:
    """Return the parametric family instance with ``B = big_time``."""
    if big_time < 2:
        raise ValueError("big_time must be >= 2 so that the two options differ")
    budget = int(big_time)
    machines = (
        Machine(1, "M1(BOTTLENECK)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_SURFACE"}), 1),
        Machine(2, "M2(JOB1-BACKUP)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_SURFACE"}), 1),
        Machine(3, "M3(JOB2-BACKUP)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_SURFACE"}), 1),
    )
    recipes = (
        Recipe("rA", "TURNING", "ROT_SURFACE", "job 1 requirement"),
        Recipe("rB", "TURNING", "ROT_SURFACE", "job 2 requirement (separate identity)"),
    )
    jobs = (
        Job(1, (Route("R1", (Operation(1, "rA", ((1, budget - 1), (2, 1))),)),)),
        Job(2, (Route("R1", (Operation(1, "rB", ((1, 1), (3, 1))),)),)),
    )
    capability = CapabilitySet(
        eligible={"rA": frozenset({1}), "rB": frozenset({1})},
        qualifiable={"rA": {2: budget}, "rB": {3: 1}},
    )
    return IppsInstance(
        instance_id=f"KNAPSACK_B{budget}",
        jobs=jobs,
        machines=machines,
        recipes=recipes,
        capability=capability,
        budget=budget,
        notes=(
            "modular capability-gain function: e1=(rA,M2) value {} weight {}, "
            "e2=(rB,M3) value 1 weight 1".format(budget - 1, budget)
        ),
        tags=("KNAPSACK_FAMILY",),
    )
