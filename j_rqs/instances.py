"""Hand-built minimal instances used by the M1 theory review and the M2 tests.

Every instance here is small enough to be solved exhaustively, so any claim made
about it can be checked against the true optimum instead of a solver incumbent.
Machine ids are contiguous ``1..m`` (a package-wide invariant).

Envelope tuple used by :func:`make_instance`::

    (name, machine_type, capable_families, supported_feature_classes, cost_factor)
"""

from __future__ import annotations

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route


def make_instance(
    instance_id: str,
    machines: dict[int, tuple[str, str, tuple[str, ...], tuple[str, ...], int]],
    recipes: list[tuple[str, str, str]],
    routes: dict[int, list[tuple[str, list[tuple[str, list[tuple[int, int]]]]]]],
    eligible: dict[str, list[int]],
    qualifiable: dict[str, dict[int, int]],
    budget: int,
    notes: str = "",
    tags: tuple[str, ...] = (),
) -> IppsInstance:
    machine_objects = tuple(
        Machine(
            machine_id=mid,
            name=name,
            machine_type=mtype,
            capable_families=frozenset(families),
            supported_feature_classes=frozenset(features),
            cost_factor=cost_factor,
        )
        for mid, (name, mtype, families, features, cost_factor) in sorted(machines.items())
    )
    recipe_objects = tuple(
        Recipe(recipe_id=rid, family=family, feature_class=feature)
        for rid, family, feature in recipes
    )
    jobs = []
    for job_id, route_list in sorted(routes.items()):
        job_routes = []
        for route_id, op_list in route_list:
            ops = tuple(
                Operation(index=index, recipe_id=rid, times=tuple(times))
                for index, (rid, times) in enumerate(op_list, start=1)
            )
            job_routes.append(Route(route_id=route_id, operations=ops))
        jobs.append(Job(job_id=job_id, routes=tuple(job_routes)))
    capability = CapabilitySet(
        eligible={r: frozenset(ms) for r, ms in eligible.items()},
        qualifiable={r: dict(costs) for r, costs in qualifiable.items()},
    )
    return IppsInstance(
        instance_id=instance_id,
        jobs=tuple(jobs),
        machines=machine_objects,
        recipes=recipe_objects,
        capability=capability,
        budget=budget,
        notes=notes,
        tags=tags,
    )


# --------------------------------------------------------------------------------------
# Capability envelopes
# --------------------------------------------------------------------------------------

ENV_LATHE = ("LATHE", "LATHE", ("TURNING", "DRILLING"),
             ("ROT_SURFACE", "HOLE", "THREAD"), 1)
ENV_MILL = ("MILL", "MILL", ("MILLING", "DRILLING"), ("SLOT", "FLAT", "HOLE"), 1)
ENV_MC = ("MACHINING_CENTER", "MACHINING_CENTER", ("TURNING", "MILLING", "DRILLING"),
          ("ROT_SURFACE", "THREAD", "SLOT", "FLAT", "HOLE"), 2)
ENV_DRILL = ("DRILL", "DRILL", ("DRILLING",), ("HOLE",), 1)
ENV_GRINDER = ("GRINDER", "GRINDER", ("GRINDING",), ("ROT_SURFACE", "FLAT"), 2)

# turning-only and milling-only envelopes used by CE4
ENV_TURN_ONLY = ("T-LATHE", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1)
ENV_MILL_ONLY = ("MILL-ONLY", "MILL", ("MILLING",), ("SLOT",), 1)
ENV_TM = ("T/M-CENTER", "MACHINING_CENTER", ("TURNING", "MILLING"),
          ("ROT_SURFACE", "SLOT"), 1)


def _labelled(prefix: str, envelope):
    name, mtype, families, features, cost_factor = envelope
    return (f"{prefix}({name})", mtype, families, features, cost_factor)


def private_recipe_is_essential() -> IppsInstance:
    """CE1 -- refutes "only a recipe shared by several operations can be essential".

    Recipe ``rB`` is required by exactly one operation in the whole instance, yet
    qualifying its backup machine cuts the makespan from 14 to 10.
    """
    return make_instance(
        "CE1_private_recipe_essential",
        machines={1: _labelled("M1", ENV_LATHE), 2: _labelled("M2", ENV_DRILL)},
        recipes=[("rA", "TURNING", "ROT_SURFACE"), ("rB", "DRILLING", "HOLE")],
        routes={1: [("R1", [("rA", [(1, 5)]), ("rB", [(1, 9), (2, 5)])])]},
        eligible={"rA": [1], "rB": [1]},
        qualifiable={"rA": {}, "rB": {2: 2}},
        budget=2,
        notes="private recipe rB qualification: Cmax 14 -> 10",
        tags=("CE1",),
    )


def expensive_qualification_is_essential() -> IppsInstance:
    """CE2 -- refutes "qualifications above a cost threshold can be safely pruned".

    At B=9 the *expensive* option is uniquely optimal (Cmax 6); the cheap option
    gives only Cmax 13.  Cost and makespan live in different units and cost enters
    only through the constraint, so no cost-only threshold is safe.
    """
    return make_instance(
        "CE2_expensive_is_essential",
        machines={
            1: _labelled("M1", ENV_LATHE),
            2: _labelled("M2", ENV_MILL),
            3: _labelled("M3", ENV_DRILL),
        },
        recipes=[("rA", "TURNING", "ROT_SURFACE"), ("rB", "DRILLING", "HOLE")],
        routes={1: [("R1", [("rA", [(1, 5)]), ("rB", [(1, 9), (2, 8), (3, 1)])])]},
        eligible={"rA": [1], "rB": [1]},
        qualifiable={"rA": {}, "rB": {2: 2, 3: 9}},
        budget=9,
        notes="expensive (rB,M3)=9 -> Cmax 6; cheap (rB,M2)=2 -> Cmax 13",
        tags=("CE2",),
    )


def nonconcavity_without_sharing_or_routes() -> IppsInstance:
    """CE3 -- non-concave Cmax(B) with a single route and no recipe sharing.

    One job, one route, three sequential operations; every recipe is used exactly
    once and every operation is eligible only on bottleneck machine M1.
    ``Cmax(0)=30, Cmax(2)=21, Cmax(6)=21, Cmax(8)=12, Cmax(12)=12`` so the
    marginal gain per unit cost runs ``4.5, 0, 4.5, 0`` -- not non-increasing,
    hence not concave, with no sharing and no route choice involved.
    """
    return make_instance(
        "CE3_nonconcave_no_sharing_no_routes",
        machines={
            1: _labelled("M1", ENV_LATHE),
            2: _labelled("M2", ENV_MILL),
            3: _labelled("M3", ENV_MC),
        },
        recipes=[
            ("rA", "TURNING", "ROT_SURFACE"),
            ("rB", "TURNING", "THREAD"),
            ("rC", "DRILLING", "HOLE"),
        ],
        routes={1: [("R1", [
            ("rA", [(1, 10), (3, 1)]),
            ("rB", [(1, 10), (3, 1)]),
            ("rC", [(1, 10), (2, 1), (3, 2)]),
        ])]},
        eligible={"rA": [1], "rB": [1], "rC": [1]},
        qualifiable={"rA": {3: 6}, "rB": {3: 6}, "rC": {2: 2, 3: 3}},
        budget=12,
        notes="single route, no sharing: marginal gain per unit cost is 4.5, 0, 4.5, 2.25",
        tags=("CE3",),
    )


def qualification_enables_a_route() -> IppsInstance:
    """CE4 -- one qualification flips a job from route R1 to route R2.

    The activated capability serves an operation that is *not executed* in the
    B=0 optimum, which is why incumbent-critical-path reasoning cannot see it.
    ``Cmax(B=0)=18`` (job 1 uses R1) and ``Cmax(B=3)=8`` (job 1 flips to R2).
    """
    return make_instance(
        "CE4_qualification_flips_route",
        machines={
            1: _labelled("M1", ENV_TURN_ONLY),
            2: _labelled("M2", ENV_MILL_ONLY),
            3: _labelled("M3", ENV_TM),
        },
        recipes=[
            ("r1", "TURNING", "ROT_SURFACE"),
            ("r2", "MILLING", "SLOT"),
            ("r4", "TURNING", "ROT_SURFACE"),
        ],
        routes={
            1: [
                ("R1", [("r1", [(1, 10), (3, 10)])]),
                ("R2", [("r2", [(3, 20), (2, 2)])]),
            ],
            2: [("R1", [("r4", [(1, 8), (3, 8)])])],
        },
        eligible={"r1": [1], "r2": [3], "r4": [1]},
        qualifiable={"r1": {3: 4}, "r2": {2: 3}, "r4": {3: 4}},
        budget=3,
        notes="qualifying (r2,M2) for 3 units flips job 1 from R1 to R2; 18 -> 8",
        tags=("CE4",),
    )


def sharing_multiplies_one_qualification() -> tuple[IppsInstance, IppsInstance]:
    """CE6 -- identical physical requirements, only recipe identity (sharing) differs.

    ``r*`` is required by one operation of each of three jobs. With sharing, one
    activation (cost 3) serves all three operations; with private identities the
    same physical target needs three activations (cost 9 in total). At B=4 the
    shared instance reaches Cmax 3 while the private one is stuck at 18.
    """
    shared = make_instance(
        "CE6_sharing_shared",
        machines={1: _labelled("M1", ENV_LATHE), 2: _labelled("M2", ENV_MILL)},
        recipes=[("r*", "DRILLING", "HOLE")],
        routes={j: [("R1", [("r*", [(1, 9), (2, 1)])])] for j in (1, 2, 3)},
        eligible={"r*": [1]},
        qualifiable={"r*": {2: 3}},
        budget=4,
        notes="one shared recipe: a single activation serves three jobs",
        tags=("CE6", "SHARED"),
    )
    private = make_instance(
        "CE6_sharing_private",
        machines={1: _labelled("M1", ENV_LATHE), 2: _labelled("M2", ENV_MILL)},
        recipes=[
            ("r1", "DRILLING", "HOLE"),
            ("r2", "DRILLING", "HOLE"),
            ("r3", "DRILLING", "HOLE"),
        ],
        routes={
            1: [("R1", [("r1", [(1, 9), (2, 1)])])],
            2: [("R1", [("r2", [(1, 9), (2, 1)])])],
            3: [("R1", [("r3", [(1, 9), (2, 1)])])],
        },
        eligible={"r1": [1], "r2": [1], "r3": [1]},
        qualifiable={"r1": {2: 3}, "r2": {2: 3}, "r3": {2: 3}},
        budget=4,
        notes="identical physical requirements, private recipe identities",
        tags=("CE6", "PRIVATE"),
    )
    return shared, private


def recipe_without_any_eligible_machine() -> IppsInstance:
    """CE7 -- a route that only becomes usable after paying for a qualification.

    Recipe ``rX`` has ``E = {}``: at B=0 the route R2 of job 1 cannot be executed
    at all, so route selection and qualification are coupled through feasibility
    rather than only through the objective.
    """
    return make_instance(
        "CE7_recipe_needs_qualification",
        machines={
            1: _labelled("M1", ENV_LATHE),
            2: _labelled("M2", ENV_GRINDER),
            3: ("M3(GRINDER-SLOW)", "GRINDER", ("GRINDING",), ("ROT_SURFACE", "FLAT"), 3),
        },
        recipes=[
            ("rA", "TURNING", "ROT_SURFACE"),
            ("rX", "GRINDING", "FLAT"),
        ],
        routes={
            1: [
                ("R1", [("rA", [(1, 9)])]),
                ("R2", [("rX", [(2, 1), (3, 1)])]),
            ],
            2: [("R1", [("rA", [(1, 6)])])],
        },
        eligible={"rA": [1], "rX": []},
        qualifiable={"rA": {}, "rX": {2: 4, 3: 6}},
        budget=0,
        notes="rX has no eligible machine: R2 is only usable after qualification",
        tags=("CE7",),
    )


def budget_below_requirement(budget: int = 3) -> IppsInstance:
    """CE8 -- every route needs a qualification that the budget cannot afford.

    The single route requires recipe ``rX``, which has no eligible machine; the
    only qualifiable machine costs 5 while the budget is 3.  Both solution paths
    must report infeasibility rather than fabricate a feasible-looking plan.
    """
    return make_instance(
        "CE8_budget_below_requirement",
        machines={
            1: _labelled("M1", ENV_LATHE),
            2: _labelled("M2", ENV_GRINDER),
        },
        recipes=[("rX", "GRINDING", "FLAT")],
        routes={1: [("R1", [("rX", [(2, 4)])])]},
        eligible={"rX": []},
        qualifiable={"rX": {2: 5}},
        budget=budget,
        notes="rX needs a qualification costing 5 while the budget is 3",
        tags=("CE8", "INFEASIBLE"),
    )


def degenerate_fjsp() -> IppsInstance:
    """A plain FJSP: one route per job, no qualifiable capability at all."""
    return make_instance(
        "DEG_fjsp",
        machines={
            1: _labelled("M1", ENV_LATHE),
            2: _labelled("M2", ENV_MILL),
            3: _labelled("M3", ENV_DRILL),
        },
        recipes=[
            ("f1", "TURNING", "ROT_SURFACE"),
            ("f2", "MILLING", "SLOT"),
            ("f3", "DRILLING", "HOLE"),
        ],
        routes={
            1: [("R1", [("f1", [(1, 3)]), ("f2", [(2, 4)])])],
            2: [("R1", [("f3", [(1, 6), (2, 5), (3, 2)]), ("f2", [(2, 3)])])],
        },
        eligible={"f1": [1], "f2": [2], "f3": [1, 2, 3]},
        qualifiable={"f1": {}, "f2": {}, "f3": {}},
        budget=0,
        notes="one route per job, every option already eligible, no qualification",
        tags=("DEGENERATE",),
    )
