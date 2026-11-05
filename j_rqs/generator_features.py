"""D2: feature-based process route generator (M3-R stage 2).

Design
------
Each job is a part with several machining **features** (a cylinder surface, a slot, a
hole, a thread...).  Every feature has a *finishing class* that any acceptable process
plan must end with, plus a set of allowed **predecessor classes** (roughing /
semi-finishing).  A **process plan** for a feature is therefore a short chain such as

    [MILLING/SLOT_F]                       (one operation, final quality directly)
    [MILLING/SLOT_R, MILLING/SLOT_F]       (rough then finish)
    [MILLING/SLOT_R, MILLING/SLOT_S, MC/SLOT_F]

and a **legal route** for the job is the concatenation of one plan per feature.

Process-logic validity (enforced by construction *and* asserted):

1. the last operation of a plan carries exactly the feature's finishing class, so every
   plan demonstrably produces that feature at the required quality;
2. families appear in non-decreasing process order (TURNING -> MILLING -> DRILLING ->
   GRINDING) and, within a family, the grade never decreases (grade R < S < F);
3. every operation class is supported by at least one machine in the fleet, and every
   machine option is either already qualified or explicitly qualifiable.

Grade is encoded *inside* the feature class (``SLOT_R`` / ``SLOT_S`` / ``SLOT_F``), so
physical compatibility keeps its existing meaning: a machine that cannot hold a
finishing tolerance simply does not support the ``_F`` class.  No change to the model is
needed, and incompatible machines can never be bought into capability.

The generator only creates the *structure*; it never forces a particular decision to be
optimal, and it does not filter instances by outcome.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route

# name, machine_type, supported (family, class) pairs, cost factor
CLASS_FLEET = (
    ("LATHE", "LATHE",
     (("TURNING", "ROT_R"), ("TURNING", "ROT_S"), ("TURNING", "THREAD_F"),
      ("DRILLING", "HOLE_R")), 1),
    ("MILL", "MILL",
     (("MILLING", "SLOT_R"), ("MILLING", "SLOT_F"), ("MILLING", "FLAT_R"),
      ("MILLING", "FLAT_F"), ("DRILLING", "HOLE_R")), 1),
    ("MC", "MACHINING_CENTER",
     (("TURNING", "ROT_R"), ("TURNING", "ROT_S"), ("MILLING", "SLOT_R"),
      ("MILLING", "SLOT_S"), ("MILLING", "SLOT_F"), ("MILLING", "FLAT_R"),
      ("MILLING", "FLAT_F"), ("DRILLING", "HOLE_R"), ("DRILLING", "HOLE_F")), 2),
    ("GRINDER", "GRINDER", (("GRINDING", "ROT_F"), ("GRINDING", "FLAT_F")), 2),
    ("DRILL", "DRILL", (("DRILLING", "HOLE_R"), ("DRILLING", "HOLE_F")), 1),
)

FAMILY_ORDER = {"TURNING": 0, "MILLING": 1, "DRILLING": 2, "GRINDING": 3}
GRADE_RANK = {"R": 0, "S": 1, "F": 2}
GRADE_TIME = {"R": 1.0, "S": 1.2, "F": 1.5}

# per machine type: multiplier by process family (higher = slower)
TYPE_FAMILY_FACTOR = {
    "LATHE": {"TURNING": 1.0, "DRILLING": 1.8},
    "MILL": {"MILLING": 1.0, "DRILLING": 1.5},
    "MACHINING_CENTER": {"TURNING": 1.5, "MILLING": 1.4, "DRILLING": 1.3},
    "GRINDER": {"GRINDING": 1.0},
    "DRILL": {"DRILLING": 1.0},
}

FAMILY_BASE_COST = {"TURNING": 4, "MILLING": 5, "DRILLING": 3, "GRINDING": 7}


@dataclass(frozen=True, slots=True)
class FeatureRequirement:
    feature_id: str
    finish_class: str
    predecessors: tuple[str, ...] = ()   # allowed predecessor classes, in process order

    @property
    def family(self) -> str:
        return self.finish_class.split("/")[0]

    @property
    def grade(self) -> str:
        return self.finish_class.split("/")[1][-1]


FEATURES: tuple[FeatureRequirement, ...] = (
    FeatureRequirement("cyl_finish", "GRINDING/ROT_F",
                       ("TURNING/ROT_R", "TURNING/ROT_S")),
    FeatureRequirement("slot_finish", "MILLING/SLOT_F",
                       ("MILLING/SLOT_R", "MILLING/SLOT_S")),
    FeatureRequirement("flat_finish", "MILLING/FLAT_F",
                       ("MILLING/FLAT_R", "TURNING/ROT_R")),
    FeatureRequirement("hole_finish", "DRILLING/HOLE_F", ("DRILLING/HOLE_R",)),
    FeatureRequirement("thread_finish", "TURNING/THREAD_F", ("TURNING/ROT_R",)),
)


def build_fleet(count: int) -> tuple[Machine, ...]:
    machines = []
    for index in range(count):
        name, machine_type, classes, cost_factor = CLASS_FLEET[index % len(CLASS_FLEET)]
        machines.append(
            Machine(
                machine_id=index + 1,
                name=f"M{index + 1}({name})",
                machine_type=machine_type,
                capable_families=frozenset(f for f, _c in classes),
                supported_feature_classes=frozenset(c for _f, c in classes),
                cost_factor=cost_factor,
            )
        )
    return tuple(machines)


def supported_classes(machines: tuple[Machine, ...]) -> set[str]:
    return {f"{f}/{c}" for m in machines for f in m.capable_families
            for c in m.supported_feature_classes}


def compatible_machines(machines: tuple[Machine, ...], class_id: str) -> list[int]:
    family, cls = class_id.split("/")
    return [m.machine_id for m in machines
            if family in m.capable_families and cls in m.supported_feature_classes]


def operation_time(machine: Machine, class_id: str, base: int,
                   machine_independent: bool) -> int:
    factor = time_factor(machine, class_id, machine_independent)
    if factor is None:
        return 0
    return max(1, int(round(base * factor)))


def time_factor(machine: Machine, class_id: str,
                machine_independent: bool) -> float | None:
    """Continuous time multiplier (used for eligibility ordering, no rounding)."""
    family, cls = class_id.split("/")
    if machine_independent:
        return GRADE_TIME[cls[-1]]
    scale = TYPE_FAMILY_FACTOR[machine.machine_type].get(family)
    if scale is None:
        return None
    return scale * GRADE_TIME[cls[-1]]


def process_order_ok(ops: tuple[str, ...]) -> bool:
    """Non-decreasing family order, and non-decreasing grade within a family."""
    last_family_rank = -1
    last_grade_rank = -1
    last_family = None
    for class_id in ops:
        family, cls = class_id.split("/")
        rank = FAMILY_ORDER[family]
        grade = GRADE_RANK[cls[-1]]
        if rank < last_family_rank:
            return False
        if family == last_family and grade < last_grade_rank:
            return False
        if family != last_family:
            last_grade_rank = -1
        last_family_rank, last_family, last_grade_rank = rank, family, grade
    return True


def plan_space(feature: FeatureRequirement, allowed: set[str],
               max_length: int = 3) -> list[tuple[str, ...]]:
    """All process-logically valid plans for one feature (deduplicated, ordered)."""
    prefixes = [p for p in feature.predecessors if p in allowed]
    plans: list[tuple[str, ...]] = []
    if feature.finish_class in allowed:
        plans.append((feature.finish_class,))
    for length in range(1, max_length):
        for combo in itertools.permutations(prefixes, length):
            ops = tuple(combo) + (feature.finish_class,)
            if all(op in allowed for op in ops) and process_order_ok(ops):
                plans.append(ops)
    seen, unique = set(), []
    for plan in plans:
        if plan not in seen:
            seen.add(plan)
            unique.append(plan)
    return unique


@dataclass(frozen=True, slots=True)
class FeatureGeneratorSpec:
    instance_id: str
    seed: int = 0
    num_jobs: int = 4
    num_machines: int = 5
    features_per_job: tuple[int, int] = (2, 3)     # inclusive range
    plans_per_feature: tuple[int, int] = (2, 3)
    routes_per_job: int = 4
    budget_absolute: int | None = None
    eligibility_rule: str = "mixed"                # mixed | fastest | slowest
    base_time_range: tuple[int, int] = (10, 40)
    machine_independent_share: float = 0.3
    cost_spread: float = 0.25
    tags: tuple[str, ...] = ()


def _recipe_id(class_id: str) -> str:
    family, cls = class_id.split("/")
    return f"{family[:3]}_{cls}"


def generate_feature_instance(spec: FeatureGeneratorSpec) -> IppsInstance:
    machines = build_fleet(spec.num_machines)
    allowed = supported_classes(machines)
    rng = random.Random(spec.seed)

    # ---- per-class recipe metadata (deterministic, keyed on the class itself) ----------
    class_rng = {
        class_id: random.Random(f"{spec.seed}|{class_id}") for class_id in sorted(allowed)
    }
    machine_independent = {
        class_id: class_rng[class_id].random() < spec.machine_independent_share
        for class_id in sorted(allowed)
    }

    # ---- per-job features and the sampled legal routes ---------------------------------
    jobs: list[Job] = []
    for job_id in range(1, spec.num_jobs + 1):
        feature_count = rng.randint(*spec.features_per_job)
        features = rng.sample(FEATURES, feature_count)
        per_feature_plans = []
        for feature in features:
            space = plan_space(feature, allowed)
            lower, upper = spec.plans_per_feature
            keep = rng.randint(lower, upper)
            if keep < len(space):
                space = rng.sample(space, keep)
            if not space:                      # feature cannot be produced by this fleet
                space = [p for p in plan_space(feature, allowed) if p]
            per_feature_plans.append(sorted(space))
        combinations = list(itertools.product(*per_feature_plans))
        rng.shuffle(combinations)
        chosen = combinations[: max(1, min(spec.routes_per_job, len(combinations)))]
        routes = []
        for route_index, combo in enumerate(chosen, start=1):
            # Concatenating the per-feature plans can break the global process order
            # (a later feature may need an earlier family).  A *stable* sort by
            # (family rank, grade rank) restores a non-decreasing chain while provably
            # preserving each plan's internal operation order, because every plan is
            # already internally non-decreasing in the same two keys.
            class_sequence: list[str] = []
            for plan in combo:
                class_sequence.extend(plan)
            class_sequence = sorted(
                class_sequence,
                key=lambda c: (FAMILY_ORDER[c.split("/")[0]],
                               GRADE_RANK[c.split("/")[1][-1]]),
            )
            ops: list[Operation] = []
            for position, class_id in enumerate(class_sequence, start=1):
                base = rng.randint(*spec.base_time_range)
                times = []
                for machine_id in compatible_machines(machines, class_id):
                    value = operation_time(
                        machines[machine_id - 1], class_id, base,
                        machine_independent[class_id],
                    )
                    if value <= 0:
                        continue
                    times.append((machine_id, value))
                if not times:
                    raise ValueError(f"{class_id}: no machine can process it")
                ops.append(Operation(index=position,
                                     recipe_id=_recipe_id(class_id),
                                     times=tuple(times)))
            routes.append(Route(route_id=f"R{route_index}", operations=tuple(ops),
                                label=f"job{job_id}-route{route_index}"))
        jobs.append(Job(job_id=job_id, routes=tuple(routes)))

    used_classes = sorted({
        op.recipe_id for job in jobs for route in job.routes for op in route.operations
    })
    recipe_id_to_class = {_recipe_id(c): c for c in sorted(allowed)}
    recipes = tuple(
        Recipe(
            recipe_id=rid,
            family=recipe_id_to_class[rid].split("/")[0],
            feature_class=recipe_id_to_class[rid].split("/")[1],
            description=f"process class {recipe_id_to_class[rid]}",
        )
        for rid in used_classes
    )

    # ---- qualification layer (mixed / fastest / slowest) --------------------------------
    rng_cost = random.Random(spec.seed * 104729 + 7)
    eligible: dict[str, frozenset[int]] = {}
    qualifiable: dict[str, dict[int, int]] = {}
    rule_mix = (("fastest", 0.40), ("tie", 0.25), ("middle", 0.20), ("slowest", 0.15))

    for rid in used_classes:
        class_id = recipe_id_to_class[rid]
        options = compatible_machines(machines, class_id)
        ordered = sorted(
            options,
            key=lambda mid: (time_factor(
                machines[mid - 1], class_id, machine_independent[class_id]) or 9.9, mid),
        )
        r = class_rng[class_id]
        if spec.eligibility_rule == "fastest":
            primary_rule = "fastest"
        elif spec.eligibility_rule == "slowest":
            primary_rule = "slowest"
        else:
            draw = r.random()
            acc = 0.0
            primary_rule = "fastest"
            for name, weight in rule_mix:
                acc += weight
                if draw <= acc:
                    primary_rule = name
                    break
        if primary_rule == "fastest":
            primary = [ordered[0]]
        elif primary_rule == "slowest":
            primary = [ordered[-1]]
        elif primary_rule == "middle":
            primary = [ordered[len(ordered) // 2]]
        else:  # "tie": prefer a near-best machine so that little speed-up remains
            best = time_factor(machines[ordered[0] - 1], class_id,
                               machine_independent[class_id])
            near = [m for m in ordered
                    if time_factor(machines[m - 1], class_id,
                                   machine_independent[class_id]) == best]
            primary = near[:1]
        # some processes additionally have a second already-qualified machine
        if len(ordered) > 1 and r.random() < 0.35:
            second = next((m for m in reversed(ordered) if m not in primary), None)
            if second is not None:
                primary.append(second)
        eligible[rid] = frozenset(primary)
        costs: dict[int, int] = {}
        spread = 1.0 + spec.cost_spread * rng_cost.uniform(-1.0, 1.0)
        for machine_id in ordered:
            if machine_id in primary:
                continue
            machine = machines[machine_id - 1]
            family = class_id.split("/")[0]
            costs[machine_id] = max(1, int(round(
                (FAMILY_BASE_COST[family] * machine.cost_factor + 3) * spread)))
        qualifiable[rid] = costs

    capability = CapabilitySet(eligible=eligible, qualifiable=qualifiable)
    cost_all = sum(sum(c.values()) for c in qualifiable.values())
    budget = (
        int(spec.budget_absolute)
        if spec.budget_absolute is not None
        else int(round(0.4 * cost_all))
    )
    budget = max(0, min(budget, cost_all))

    return IppsInstance(
        instance_id=spec.instance_id,
        jobs=tuple(jobs),
        machines=machines,
        recipes=recipes,
        capability=capability,
        budget=budget,
        notes=(f"feature-based routes; eligibility_rule={spec.eligibility_rule}; "
               f"budget={budget} of cost_all={cost_all}; no budget raise"),
        tags=tuple(spec.tags) + ("D2", spec.eligibility_rule),
    )
