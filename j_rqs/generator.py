"""Controlled instance generator for J-RQS.

Key design points
-----------------
* **Capability semantics.** A recipe is a ``(family, feature_class)`` process
  requirement. A machine declares the families it can perform and the
  feature/precision classes it can hold; physical compatibility is *derived*
  from that envelope and can never be bought with a qualification payment.
* **Sharing control.** The generator draws one ``(family, feature_class)``
  sequence from a seeded RNG and then either keeps recipe identity unique per
  operation slot (``share=False``, Paper-B-style pseudo recipes) or
  de-duplicates identity (``share=True``, real sharing). Both variants have
  *identical capability requirements* and differ only in whether one
  qualification can serve several operations -- the controlled comparison the
  stage-2 plan asks for.
* **Budget control.** The budget is set from ``budget_ratio`` against the cost of
  opening every qualifiable capability, clamped below by the route-by-route
  feasibility estimate, so generated instances are feasible by construction.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route

# name, machine_type, capable families, supported feature classes, time factors, cost factor
FLEET = (
    ("LATHE", "LATHE", ("TURNING", "DRILLING"), ("ROT_SURFACE", "THREAD", "HOLE"),
     {"TURNING": 1.0, "DRILLING": 1.8}, 1),
    ("MILL", "MILL", ("MILLING", "DRILLING"), ("SLOT", "FLAT", "ROT_SURFACE", "HOLE"),
     {"MILLING": 1.0, "DRILLING": 1.5}, 1),
    ("MC", "MACHINING_CENTER", ("TURNING", "MILLING", "DRILLING"),
     ("ROT_SURFACE", "THREAD", "SLOT", "FLAT", "HOLE"),
     {"TURNING": 1.5, "MILLING": 1.4, "DRILLING": 1.3}, 2),
    ("GRINDER", "GRINDER", ("GRINDING",), ("ROT_SURFACE", "FLAT"), {"GRINDING": 1.0}, 2),
    ("DRILL", "DRILL", ("DRILLING",), ("HOLE",), {"DRILLING": 1.0}, 1),
)

# heterogeneous qualification cost by process family
FAMILY_BASE_COST = {"TURNING": 4, "MILLING": 5, "DRILLING": 3, "GRINDING": 7}

FEATURE_REQUIREMENT = (
    ("TURNING", "ROT_SURFACE"),
    ("TURNING", "THREAD"),
    ("MILLING", "SLOT"),
    ("MILLING", "FLAT"),
    ("MILLING", "ROT_SURFACE"),
    ("DRILLING", "HOLE"),
    ("GRINDING", "ROT_SURFACE"),
    ("GRINDING", "FLAT"),
)


@dataclass(frozen=True, slots=True)
class GeneratorSpec:
    instance_id: str
    seed: int = 0
    num_jobs: int = 3
    num_machines: int = 4
    routes_per_job: int = 2
    route_length_range: tuple[int, int] = (2, 3)
    share_recipes: bool = True
    budget_ratio: float = 0.5
    base_time_range: tuple[int, int] = (3, 10)
    unqualified_recipe_fraction: float = 0.0
    tags: tuple[str, ...] = ()
    # ---- M3 additions (all default to the previous behaviour) --------------------------
    shared_pool_size: int | None = None
    shared_fraction: float = 1.0
    cost_spread: float = 0.0
    eligible_fraction: float = 1.0
    bottleneck_machine: int | None = None
    bottleneck_multiplier: int = 1
    budget_absolute: int | None = None
    eligibility_rule: str = "fastest"
    respect_budget_exactly: bool = False


def build_machines(count: int) -> tuple[Machine, ...]:
    """Build a fleet by cycling the templates, so profiles repeat when count is large."""
    machines = []
    for index in range(count):
        name, machine_type, families, features, _factors, cost_factor = FLEET[
            index % len(FLEET)
        ]
        machines.append(
            Machine(
                machine_id=index + 1,
                name=f"M{index + 1}({name})",
                machine_type=machine_type,
                capable_families=frozenset(families),
                supported_feature_classes=frozenset(features),
                cost_factor=cost_factor,
            )
        )
    return tuple(machines)


def time_factor(machine: Machine, family: str) -> float | None:
    for _name, machine_type, families, _features, factors, _cost in FLEET:
        if machine.machine_type == machine_type and family in families:
            return factors.get(family)
    return None


def compatible_machine_ids(machines: tuple[Machine, ...], recipe: Recipe) -> list[int]:
    return [
        machine.machine_id
        for machine in machines
        if recipe.family in machine.capable_families
        and recipe.feature_class in machine.supported_feature_classes
    ]


def generate_instance(spec: GeneratorSpec) -> IppsInstance:
    rng = random.Random(spec.seed)
    machines = build_machines(spec.num_machines)

    route_shapes: list[list[int]] = [
        [
            rng.randint(spec.route_length_range[0], spec.route_length_range[1])
            for _route in range(spec.routes_per_job)
        ]
        for _job in range(spec.num_jobs)
    ]
    total_slots = sum(sum(lengths) for lengths in route_shapes)
    # only requirements that at least one machine in this fleet can physically do
    achievable = {
        (family, feature)
        for machine in machines
        for family in machine.capable_families
        for feature in machine.supported_feature_classes
    }
    pool = sorted(achievable & set(FEATURE_REQUIREMENT))
    if not pool:
        raise ValueError(
            f"{spec.instance_id}: the {spec.num_machines}-machine fleet supports no "
            "requirement from FEATURE_REQUIREMENT"
        )
    # Only requirements with at least one *alternative* machine can ever involve a
    # qualification decision; requirements that only one machine can physically do make
    # the instance insensitive to the qualification budget, so they are excluded.
    with_alternative = [
        pair for pair in pool
        if len([m for m in machines
                if pair[0] in m.capable_families and pair[1] in m.supported_feature_classes]) >= 2
    ]
    if with_alternative:
        pool = with_alternative
    # Requirement sequence.  Graded sharing is applied *here*, so that the shared and
    # non-shared variants of one instance have identical physical requirements, identical
    # processing times and identical eligibility: the only difference left is how many
    # recipe identities those requirements are split across (= how often one payment is
    # needed).  The main ``rng`` stream is advanced exactly once per slot in both cases,
    # so the two variants stay strictly paired.
    rng_share = random.Random(spec.seed * 6151 + 3)
    if spec.shared_pool_size is None:
        capability_sequence = [rng.choice(pool) for _ in range(total_slots)]
    else:
        pool_size = max(1, min(int(spec.shared_pool_size), len(pool)))
        shared_pairs = [pool[index % len(pool)] for index in range(pool_size)]
        capability_sequence = []
        for _ in range(total_slots):
            fresh = rng.choice(pool)
            if rng_share.random() < spec.shared_fraction:
                capability_sequence.append(shared_pairs[rng_share.randrange(len(shared_pairs))])
            else:
                capability_sequence.append(fresh)

    recipes: dict[str, Recipe] = {}
    slot_recipe_id: list[str] = []
    if spec.share_recipes:
        # recipe identity de-duplicated by (family, feature_class): one qualification
        # serves every operation with the same physical requirement
        identity: dict[tuple[str, str], str] = {}
        for pair in capability_sequence:
            if pair not in identity:
                identity[pair] = f"R_{pair[0][:3]}_{pair[1][:4]}"
                recipes[identity[pair]] = Recipe(
                    recipe_id=identity[pair],
                    family=pair[0],
                    feature_class=pair[1],
                    description=f"shared requirement {pair[0]}/{pair[1]}",
                )
            slot_recipe_id.append(identity[pair])
    else:
        # operation-level qualification: one identity per operation slot even though the
        # physical requirement may repeat
        for slot, pair in enumerate(capability_sequence):
            rid = f"P{slot:03d}"
            recipes[rid] = Recipe(
                recipe_id=rid,
                family=pair[0],
                feature_class=pair[1],
                description=f"operation-level pseudo recipe, slot {slot}",
            )
            slot_recipe_id.append(rid)

    instance_recipes = tuple(recipes[rid] for rid in sorted(recipes))
    recipe_by_id = {recipe.recipe_id: recipe for recipe in instance_recipes}

    rng_qual = random.Random(spec.seed * 7919 + 13)
    rng_cost = random.Random(spec.seed * 104729 + 7)
    family_scale = {
        family: max(0.1, 1.0 + spec.cost_spread * rng_cost.uniform(-1.0, 1.0))
        for family in FAMILY_BASE_COST
    }
    eligible: dict[str, frozenset[int]] = {}
    qualifiable: dict[str, dict[int, int]] = {}
    for recipe in instance_recipes:
        options = compatible_machine_ids(machines, recipe)
        if not options:
            raise ValueError(
                f"recipe {recipe.recipe_id} ({recipe.family}/{recipe.feature_class}) "
                "has no physically compatible machine in this fleet"
            )
        scored = sorted(
            options,
            key=lambda mid: (time_factor(machines[mid - 1], recipe.family) or 9.9, mid),
        )
        # Eligibility rule.  "fastest" (the historical behaviour) makes the already
        # qualified machine the fastest compatible one, which structurally removes the
        # *speed-up* channel of qualification: an alternative machine can then only ever
        # relieve congestion, never shorten a single operation.  "slowest" and "fixed"
        # keep that channel alive.
        if spec.eligibility_rule == "slowest":
            scored = list(reversed(scored))
        elif spec.eligibility_rule == "fixed":
            scored = sorted(options)
        elif spec.eligibility_rule != "fastest":
            raise ValueError(f"unknown eligibility_rule {spec.eligibility_rule!r}")
        # Eligibility decisions are keyed on the *physical* requirement, not on recipe
        # identity, so that the shared and non-shared variants of one instance remain
        # strictly paired (same machines, times, eligibility and costs).
        rng_req = random.Random(f"{spec.seed}|{recipe.family}|{recipe.feature_class}")
        forced_empty = rng_req.random() < spec.unqualified_recipe_fraction
        loses_eligibility = rng_req.random() > spec.eligible_fraction
        primary = () if (forced_empty or loses_eligibility) else (scored[0],)
        eligible[recipe.recipe_id] = frozenset(primary)
        costs: dict[int, int] = {}
        for machine_id in scored:
            if machine_id in primary:
                continue
            machine = machines[machine_id - 1]
            base = FAMILY_BASE_COST[recipe.family]
            cross = 3 if machine.machine_type == "MACHINING_CENTER" else 0
            scaled = (base * machine.cost_factor + cross) * family_scale[recipe.family]
            costs[machine_id] = max(1, int(round(scaled)))
        qualifiable[recipe.recipe_id] = costs

    capability = CapabilitySet(eligible=eligible, qualifiable=qualifiable)

    slot = 0
    jobs: list[Job] = []
    for job_index, lengths in enumerate(route_shapes, start=1):
        routes: list[Route] = []
        for route_index, length in enumerate(lengths, start=1):
            ops: list[Operation] = []
            for op_index in range(1, length + 1):
                rid = slot_recipe_id[slot]
                recipe = recipe_by_id[rid]
                slot += 1
                base_time = rng.randint(spec.base_time_range[0], spec.base_time_range[1])
                times = []
                for machine_id in compatible_machine_ids(machines, recipe):
                    factor = time_factor(machines[machine_id - 1], recipe.family)
                    if factor is None:
                        continue
                    value = max(1, int(round(base_time * factor)))
                    if spec.bottleneck_machine == machine_id:
                        value = max(1, value * int(spec.bottleneck_multiplier))
                    times.append((machine_id, value))
                ops.append(Operation(index=op_index, recipe_id=rid, times=tuple(times)))
            routes.append(
                Route(
                    route_id=f"R{route_index}",
                    operations=tuple(ops),
                    label=f"job{job_index}-route{route_index}",
                )
            )
        jobs.append(Job(job_id=job_index, routes=tuple(routes)))

    probe = IppsInstance(
        instance_id=spec.instance_id,
        jobs=tuple(jobs),
        machines=machines,
        recipes=instance_recipes,
        capability=capability,
        budget=0,
        tags=spec.tags,
    )
    cost_all = sum(
        sum(capability.qualifiable_costs(recipe.recipe_id).values())
        for recipe in instance_recipes
    )
    estimate = probe.estimate_min_feasible_qualification_cost()
    if estimate is None:
        raise ValueError(f"{spec.instance_id}: structurally infeasible by construction")
    if spec.respect_budget_exactly:
        # keep the requested budget verbatim (an insufficient budget must surface as
        # INFEASIBLE rather than being silently raised)
        requested = (
            int(spec.budget_absolute)
            if spec.budget_absolute is not None
            else int(round(spec.budget_ratio * cost_all))
        )
        budget = max(0, min(requested, cost_all))
    else:
        budget = max(min(int(round(spec.budget_ratio * cost_all)), cost_all), estimate)
        if spec.budget_absolute is not None:
            budget = max(int(spec.budget_absolute), estimate)

    return IppsInstance(
        instance_id=spec.instance_id,
        jobs=tuple(jobs),
        machines=machines,
        recipes=instance_recipes,
        capability=capability,
        budget=budget,
        notes=(
            f"share_recipes={spec.share_recipes} budget_ratio={spec.budget_ratio} "
            f"seed={spec.seed} cost_all={cost_all} min_feasibility_estimate={estimate}"
        ),
        tags=tuple(spec.tags) + (("SHARED",) if spec.share_recipes else ("PRIVATE",)),
    )


def _replace(instance: IppsInstance, **changes) -> IppsInstance:
    payload = {
        "instance_id": instance.instance_id,
        "jobs": instance.jobs,
        "machines": instance.machines,
        "recipes": instance.recipes,
        "capability": instance.capability,
        "budget": instance.budget,
        "notes": instance.notes,
        "tags": instance.tags,
    }
    payload.update(changes)
    return IppsInstance(**payload)


def with_budget(instance: IppsInstance, budget: int) -> IppsInstance:
    return _replace(
        instance, budget=int(budget), instance_id=f"{instance.instance_id}@B{budget}"
    )


def total_capability_cost(instance: IppsInstance) -> int:
    return sum(
        sum(instance.capability.qualifiable_costs(r.recipe_id).values())
        for r in instance.recipes
    )


def with_max_budget(instance: IppsInstance) -> IppsInstance:
    return with_budget(instance, total_capability_cost(instance))


def with_zero_budget(instance: IppsInstance) -> IppsInstance:
    return with_budget(instance, 0)


def restrict_routes(instance: IppsInstance, keep: tuple[str, ...]) -> IppsInstance:
    """Keep only the listed route ids for every job (paired single-route control).

    Used by the M3 four-group design so that the single-route group differs from the
    multi-route group in exactly one respect: the availability of alternative routes.
    Machines, recipes, capability data, processing times and budget are untouched.
    """
    new_jobs = []
    for job in instance.jobs:
        routes = tuple(route for route in job.routes if route.route_id in keep)
        if not routes:
            raise ValueError(
                f"{instance.instance_id}: job {job.job_id} has none of the routes {keep}"
            )
        new_jobs.append(Job(job_id=job.job_id, routes=routes))
    return _replace(
        instance,
        jobs=tuple(new_jobs),
        instance_id=f"{instance.instance_id}|routes={','.join(keep)}",
    )


def capability_signature(instance: IppsInstance) -> tuple:
    """Physical capability requirement profile, independent of recipe identity.

    Returns a sorted tuple of ``(operation slot, family, feature_class, times, eligible
    machines, {machine: cost})``.  Two instances with the same signature differ only in
    *how many recipe identities* the same physical requirements are split across, which
    is exactly the sharing counterfactual used by M3.
    """
    rows = []
    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                recipe = instance.recipe(op.recipe_id)
                costs = {
                    machine_id: int(cost)
                    for machine_id, cost in sorted(
                        instance.capability.qualifiable_costs(op.recipe_id).items()
                    )
                    if machine_id in op.machines
                }
                rows.append((
                    job.job_id,
                    route.route_id,
                    op.index,
                    recipe.family,
                    recipe.feature_class,
                    op.times,
                    tuple(sorted(instance.capability.eligible_machines(op.recipe_id) & set(op.machines))),
                    tuple(sorted(costs.items())),
                ))
    return tuple(rows)
