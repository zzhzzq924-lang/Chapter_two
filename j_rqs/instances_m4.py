"""M4 minimal mechanism instance: a shared paid qualification that only a *joint* change
can remove at unchanged makespan.

Structure
---------
* ``M1`` is the already-qualified machine for class ``rS`` (6 time units per operation);
* ``M2`` can be qualified for ``rS`` at cost 3 and is fast (2 units);
* jobs A, B, C each have a fast route ``R1`` that uses ``rS`` and a slower route ``R2``
  that uses their own dedicated machine ``M3/M4/M5`` (6 units, no purchase).

Schedule S0 (all three on R1, serialised on M2): Cmax = 6, qualification cost = 3.
Schedule S1 (all three on R2, each on its own machine): Cmax = 6, cost = 0.

Any *single* job switching to R2 keeps the other two on ``rS``, so the qualification is
still needed (cost stays 3) -- the makespan does not improve either (it stays 6).  Only the
joint switch of all three users removes the capability, at the same makespan.
"""

from __future__ import annotations

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route


def shared_qualification_lock_in() -> IppsInstance:
    machines = (
        Machine(1, "M1(TURN-R)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_R"}), 1),
        Machine(2, "M2(FAST-QUALIFIABLE)", "LATHE_FINE", frozenset({"TURNING"}),
                frozenset({"ROT_R"}), 1),
        Machine(3, "M3(A-DEDICATED)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_R"}), 1),
        Machine(4, "M4(B-DEDICATED)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_R"}), 1),
        Machine(5, "M5(C-DEDICATED)", "LATHE", frozenset({"TURNING"}),
                frozenset({"ROT_R"}), 1),
    )
    recipes = (
        Recipe("rS", "TURNING", "ROT_R", "shared paid process class"),
        Recipe("rA", "TURNING", "ROT_R", "job A own class"),
        Recipe("rB", "TURNING", "ROT_R", "job B own class"),
        Recipe("rC", "TURNING", "ROT_R", "job C own class"),
    )
    jobs = []
    for index, (own_recipe, own_machine) in enumerate(
            (("rA", 3), ("rB", 4), ("rC", 5)), start=1):
        jobs.append(Job(index, (
            Route("R1", (Operation(1, "rS", ((1, 6), (2, 2))),), "fast shared route"),
            Route("R2", (Operation(1, own_recipe, ((own_machine, 6),)),), "own machine"),
        )))
    capability = CapabilitySet(
        eligible={"rS": frozenset({1}), "rA": frozenset({3}),
                  "rB": frozenset({4}), "rC": frozenset({5})},
        qualifiable={"rS": {2: 3}, "rA": {}, "rB": {}, "rC": {}},
    )
    return IppsInstance(
        instance_id="M4_shared_qualification_lock_in",
        jobs=tuple(jobs),
        machines=machines,
        recipes=recipes,
        capability=capability,
        budget=3,
        notes=("all three on R1: Cmax 6, cost 3; all three on R2: Cmax 6, cost 0; "
               "any single switch keeps the qualification in use"),
        tags=("M4", "MECHANISM"),
    )
