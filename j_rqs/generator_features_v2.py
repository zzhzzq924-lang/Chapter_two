"""D2 revision: requirement-based process validity (M3-R stage 2, revision).

What changed relative to ``generator_features.py`` (which is kept untouched)
--------------------------------------------------------------------------
1. **Finishing equivalence is now a *requirement*, not a fixed recipe.**  A feature has a
   characteristic (ROT / SLOT / FLAT / HOLE / THREAD) and a required quality grade
   (1 = finest).  Every process class carries the grade it can achieve, and a class is an
   acceptable finishing method for the feature iff its characteristic matches and its
   achievable grade is at least as fine as required.  Consequences:
     * features whose requirement admits several methods (e.g. ROT at grade 2 can be
       finished by fine turning **or** grinding) produce routes that differ in the
       finishing class;
     * features whose requirement is tight (grade 1) or whose characteristic is
       single-process (THREAD, HOLE) keep a unique finishing class -- the previous
       behaviour becomes one *subtype*, not the rule.
2. **No global family order.**  The former "TURNING -> MILLING -> DRILLING -> GRINDING"
   stable sort is removed.  Operation order now comes from (a) each plan's own template
   (explicit predecessor classes) and (b) a declared **job-level process template** that
   fixes the order of the features' stages.  Both are explicit, checkable templates.
3. Three resource environments (abundant / moderate / scarce) instead of one.

Physical compatibility keeps its original meaning: a machine can only process a class it
actually supports, and a qualification payment can never grant an incompatible machine.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from dataclasses import dataclass

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route

# --- fleet (unchanged from the accepted framework) -------------------------------------
CLASS_FLEET = (
    ("LATHE", "LATHE",
     (("TURNING", "ROT_R"), ("TURNING", "ROT_S"), ("TURNING", "THREAD_F"),
      ("DRILLING", "HOLE_R")), 1),
    ("MILL", "MILL",
     (("MILLING", "SLOT_R"), ("MILLING", "SLOT_S"), ("MILLING", "SLOT_F"),
      ("MILLING", "FLAT_R"), ("MILLING", "FLAT_S"), ("MILLING", "FLAT_F"),
      ("DRILLING", "HOLE_R")), 1),
    ("MC", "MACHINING_CENTER",
     (("TURNING", "ROT_R"), ("TURNING", "ROT_S"), ("MILLING", "SLOT_R"),
      ("MILLING", "SLOT_S"), ("MILLING", "SLOT_F"), ("MILLING", "FLAT_R"),
      ("MILLING", "FLAT_S"), ("MILLING", "FLAT_F"), ("DRILLING", "HOLE_R"),
      ("DRILLING", "HOLE_F")), 2),
    ("GRINDER", "GRINDER", (("GRINDING", "ROT_F"), ("GRINDING", "FLAT_F")), 2),
    ("DRILL", "DRILL", (("DRILLING", "HOLE_R"), ("DRILLING", "HOLE_F")), 1),
)

# quality grade a process class can achieve (1 = finest / Ra best, 3 = roughest)
PROCESS_GRADE = {
    "TURNING/ROT_R": 3, "TURNING/ROT_S": 2, "TURNING/THREAD_F": 2,
    "MILLING/SLOT_R": 3, "MILLING/SLOT_S": 2, "MILLING/SLOT_F": 1,
    "MILLING/FLAT_R": 3, "MILLING/FLAT_S": 2, "MILLING/FLAT_F": 1,
    "DRILLING/HOLE_R": 3, "DRILLING/HOLE_F": 2,
    "GRINDING/ROT_F": 1, "GRINDING/FLAT_F": 1,
}

# which families may contribute a preparatory operation before a finishing family
PREFIX_FAMILIES = {
    "TURNING": ("TURNING",),
    "MILLING": ("MILLING", "TURNING", "DRILLING"),
    "DRILLING": ("DRILLING", "MILLING", "TURNING"),
    "GRINDING": ("TURNING", "MILLING"),
}

# explicit pre-plan templates for cases the generic rule cannot express
EXTRA_PREFIXES = {
    # threading is always preceded by turning the matching cylinder
    "TURNING/THREAD_F": ("TURNING/ROT_R", "TURNING/ROT_S"),
}

GRADE_TIME = {1: 1.6, 2: 1.25, 3: 1.0}
TYPE_FAMILY_FACTOR = {
    "LATHE": {"TURNING": 1.0, "DRILLING": 1.8},
    "MILL": {"MILLING": 1.0, "DRILLING": 1.5},
    "MACHINING_CENTER": {"TURNING": 1.5, "MILLING": 1.4, "DRILLING": 1.3},
    "GRINDER": {"GRINDING": 1.0},
    "DRILL": {"DRILLING": 1.0},
}
FAMILY_BASE_COST = {"TURNING": 4, "MILLING": 5, "DRILLING": 3, "GRINDING": 7}


@dataclass(frozen=True, slots=True)
class FeatureRequirementV2:
    """A final technical requirement: characteristic + required quality grade."""

    feature_id: str
    characteristic: str          # ROT | SLOT | FLAT | HOLE | THREAD
    required_grade: int          # 1 = finest
    description: str = ""


FEATURES_V2: tuple[FeatureRequirementV2, ...] = (
    FeatureRequirementV2("f_cyl_mid", "ROT", 2, "cylindrical surface, medium quality"),
    FeatureRequirementV2("f_cyl_fine", "ROT", 1, "cylindrical surface, fine quality"),
    FeatureRequirementV2("f_slot_mid", "SLOT", 2, "slot, medium quality"),
    FeatureRequirementV2("f_slot_fine", "SLOT", 1, "slot, fine quality"),
    FeatureRequirementV2("f_flat_mid", "FLAT", 2, "plane face, medium quality"),
    FeatureRequirementV2("f_flat_fine", "FLAT", 1, "plane face, fine quality"),
    FeatureRequirementV2("f_hole_fine", "HOLE", 2, "hole, finished"),
    FeatureRequirementV2("f_thread_mid", "THREAD", 2, "thread"),
)


def characteristic_of(class_id: str) -> str:
    return class_id.split("/")[1].rsplit("_", 1)[0]


def family_of(class_id: str) -> str:
    return class_id.split("/")[0]


def build_fleet(count: int) -> tuple[Machine, ...]:
    machines = []
    for index in range(count):
        _name, machine_type, classes, cost_factor = CLASS_FLEET[index % len(CLASS_FLEET)]
        machines.append(
            Machine(
                machine_id=index + 1,
                name=f"M{index + 1}({machine_type})",
                machine_type=machine_type,
                capable_families=frozenset(f for f, _c in classes),
                supported_feature_classes=frozenset(c for _f, c in classes),
                cost_factor=cost_factor,
            )
        )
    return tuple(machines)


def supported_classes(machines: tuple[Machine, ...]) -> set[str]:
    """The classes that actually exist: only pairs *declared* by some machine type.

    The model derives physical compatibility as a cross product of a machine's capable
    families and its supported feature classes, which would also admit meaningless pairs
    such as ``TURNING/SLOT_S``.  The fleet declarations are the source of truth for which
    (family, class) pairs exist, so the generated class universe is the declared set
    restricted to the machines actually built.
    """
    declared = {f"{family}/{cls}" for _n, _t, classes, _c in CLASS_FLEET
                for family, cls in classes}
    families = {f for m in machines for f in m.capable_families}
    classes = {c for m in machines for c in m.supported_feature_classes}
    return {pair for pair in declared
            if pair.split("/")[0] in families and pair.split("/")[1] in classes}


def compatible_machines(machines: tuple[Machine, ...], class_id: str) -> list[int]:
    family, cls = class_id.split("/")
    return [m.machine_id for m in machines
            if family in m.capable_families and cls in m.supported_feature_classes]


def time_factor(machine: Machine, class_id: str, machine_independent: bool) -> float | None:
    family, cls = class_id.split("/")
    grade = PROCESS_GRADE[class_id]
    if machine_independent:
        return GRADE_TIME[grade]
    scale = TYPE_FAMILY_FACTOR[machine.machine_type].get(family)
    if scale is None:
        return None
    return scale * GRADE_TIME[grade]


def operation_time(machine, class_id, base, machine_independent) -> int:
    factor = time_factor(machine, class_id, machine_independent)
    return 0 if factor is None else max(1, int(round(base * factor)))


def acceptable_finishing_classes(feature: FeatureRequirementV2,
                                 allowed: set[str]) -> list[str]:
    """Rule-based validity: same characteristic and grade at least as fine as required."""
    return sorted(
        c for c in allowed
        if characteristic_of(c) == feature.characteristic
        and PROCESS_GRADE[c] <= feature.required_grade
    )


def prefixes_for(finishing: str, feature: FeatureRequirementV2,
                 allowed: set[str]) -> list[str]:
    """Preparatory classes that may precede a given finishing class."""
    result = set()
    for class_id in allowed:
        if characteristic_of(class_id) != feature.characteristic:
            continue
        if PROCESS_GRADE[class_id] <= PROCESS_GRADE[finishing]:
            continue
        if family_of(class_id) not in PREFIX_FAMILIES[family_of(finishing)]:
            continue
        result.add(class_id)
    for class_id in EXTRA_PREFIXES.get(finishing, ()):
        if class_id in allowed:
            result.add(class_id)
    return sorted(result)


def plan_templates(feature: FeatureRequirementV2,
                   allowed: set[str]) -> list[tuple[str, ...]]:
    """Legal process plans for one feature: finishing class + optional precursors."""
    plans: list[tuple[str, ...]] = []
    for finishing in acceptable_finishing_classes(feature, allowed):
        plans.append((finishing,))
        for prefix in prefixes_for(finishing, feature, allowed):
            plans.append((prefix, finishing))
            for second in prefixes_for(prefix, feature, allowed):
                candidate = (second, prefix, finishing)
                if (PROCESS_GRADE[second] > PROCESS_GRADE[prefix]
                        and family_of(second) in PREFIX_FAMILIES[family_of(prefix)]):
                    plans.append(candidate)
    seen, unique = set(), []
    for plan in plans:
        if plan not in seen:
            seen.add(plan)
            unique.append(plan)
    return unique


# --- declared job-level process templates (replace the former global family order) -----
JOB_TEMPLATES = ("rough_then_finish", "feature_by_feature", "datum_first")


def order_operations(plans: list[tuple[str, ...]], template: str) -> list[str]:
    """Order the operations of one route according to a declared template.

    ``rough_then_finish`` splits each plan into its roughest stage and the finer stages;
    because a plan's grades strictly decrease, the split provably preserves every plan's
    internal order.  ``feature_by_feature`` keeps each feature's plan intact.
    ``datum_first`` completes the first feature (the datum surface) before the others.
    """
    if template == "feature_by_feature":
        return [c for plan in plans for c in plan]
    if template == "rough_then_finish":
        rough = [c for plan in plans for c in plan if PROCESS_GRADE[c] == 3]
        finer = [c for plan in plans for c in plan if PROCESS_GRADE[c] != 3]
        return rough + finer
    if template == "datum_first":
        if not plans:
            return []
        head = list(plans[0])
        tail = [c for plan in plans[1:] for c in plan]
        return head + tail
    raise ValueError(f"unknown job template {template!r}")


@dataclass(frozen=True, slots=True)
class FeatureGeneratorSpecV2:
    instance_id: str
    seed: int = 0
    num_jobs: int = 4
    num_machines: int = 5
    features_per_job: tuple[int, int] = (2, 3)
    routes_per_job: int = 4
    resource_environment: str = "moderate"     # abundant | moderate | scarce
    budget_absolute: int | None = None
    base_time_range: tuple[int, int] = (10, 40)
    machine_independent_share: float = 0.3
    cost_spread: float = 0.25
    tags: tuple[str, ...] = ()


def _recipe_id(class_id: str) -> str:
    family, cls = class_id.split("/")
    return f"{family[:3]}_{cls}"


def generate_feature_instance_v2(spec: FeatureGeneratorSpecV2) -> IppsInstance:
    machines = build_fleet(spec.num_machines)
    allowed = supported_classes(machines)
    rng = random.Random(spec.seed)
    class_rng = {c: random.Random(f"{spec.seed}|{c}") for c in sorted(allowed)}
    machine_independent = {
        c: class_rng[c].random() < spec.machine_independent_share for c in sorted(allowed)
    }

    jobs: list[Job] = []
    template_used: dict[int, str] = {}
    for job_id in range(1, spec.num_jobs + 1):
        feature_count = rng.randint(*spec.features_per_job)
        features = rng.sample(FEATURES_V2, feature_count)
        plan_space: list[list[tuple[str, ...]]] = []
        for feature in features:
            space = plan_templates(feature, allowed)
            if not space:
                raise ValueError(f"{feature.feature_id}: no legal plan in this fleet")
            keep = rng.randint(1, min(3, len(space)))
            if keep < len(space):
                space = rng.sample(space, keep)
            plan_space.append(sorted(space))
        combinations = list(itertools.product(*plan_space))
        rng.shuffle(combinations)
        chosen = combinations[: max(1, min(spec.routes_per_job, len(combinations)))]
        template = rng.choice(JOB_TEMPLATES)
        template_used[job_id] = template
        routes = []
        for route_index, combo in enumerate(chosen, start=1):
            class_sequence = order_operations(list(combo), template)
            ops: list[Operation] = []
            for position, class_id in enumerate(class_sequence, start=1):
                base = rng.randint(*spec.base_time_range)
                times = []
                for machine_id in compatible_machines(machines, class_id):
                    value = operation_time(machines[machine_id - 1], class_id, base,
                                           machine_independent[class_id])
                    if value > 0:
                        times.append((machine_id, value))
                if not times:
                    raise ValueError(f"{class_id}: no machine can process it")
                ops.append(Operation(index=position, recipe_id=_recipe_id(class_id),
                                     times=tuple(times)))
            routes.append(Route(route_id=f"R{route_index}", operations=tuple(ops),
                                label=f"job{job_id}-{template}-route{route_index}"))
        jobs.append(Job(job_id=job_id, routes=tuple(routes)))

    used = sorted({op.recipe_id for job in jobs for route in job.routes
                   for op in route.operations})
    rid_to_class = {_recipe_id(c): c for c in sorted(allowed)}
    recipes = tuple(
        Recipe(recipe_id=rid,
               family=rid_to_class[rid].split("/")[0],
               feature_class=rid_to_class[rid].split("/")[1],
               description=f"process class {rid_to_class[rid]}")
        for rid in used
    )

    # ---- qualification layer per resource environment -----------------------------------
    rng_cost = random.Random(spec.seed * 104729 + 7)
    eligible: dict[str, frozenset[int]] = {}
    qualifiable: dict[str, dict[int, int]] = {}
    rule_mix = (("fastest", 0.40), ("tie", 0.25), ("middle", 0.20), ("slowest", 0.15))
    for rid in used:
        class_id = rid_to_class[rid]
        options = compatible_machines(machines, class_id)
        r = class_rng[class_id]
        if spec.resource_environment == "abundant":
            primary = list(options)
        else:
            ordered = sorted(options, key=lambda mid: (
                time_factor(machines[mid - 1], class_id, machine_independent[class_id])
                or 9.9, mid))
            draw = r.random()
            acc, primary_rule = 0.0, "fastest"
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
            else:
                best = time_factor(machines[ordered[0] - 1], class_id,
                                   machine_independent[class_id])
                near = [m for m in ordered
                        if time_factor(machines[m - 1], class_id,
                                       machine_independent[class_id]) == best]
                primary = near[:1]
            if len(ordered) > 1 and r.random() < 0.35:
                second = next((m for m in reversed(ordered) if m not in primary), None)
                if second is not None:
                    primary.append(second)
            if spec.resource_environment == "scarce" and r.random() < 0.5:
                primary = []          # this class can only be used after paying for it
        eligible[rid] = frozenset(primary)
        spread = 1.0 + spec.cost_spread * rng_cost.uniform(-1.0, 1.0)
        costs = {}
        for machine_id in options:
            if machine_id in primary:
                continue
            machine = machines[machine_id - 1]
            family = class_id.split("/")[0]
            costs[machine_id] = max(1, int(round(
                (FAMILY_BASE_COST[family] * machine.cost_factor + 3) * spread)))
        qualifiable[rid] = costs

    capability = CapabilitySet(eligible=eligible, qualifiable=qualifiable)
    cost_all = sum(sum(c.values()) for c in qualifiable.values())
    if spec.resource_environment == "abundant":
        default_budget = 0
    elif spec.resource_environment == "moderate":
        default_budget = int(round(0.4 * cost_all))
    else:
        default_budget = int(round(0.25 * cost_all))
    budget = int(spec.budget_absolute) if spec.budget_absolute is not None else default_budget
    budget = max(0, min(budget, cost_all))

    return IppsInstance(
        instance_id=spec.instance_id,
        jobs=tuple(jobs),
        machines=machines,
        recipes=recipes,
        capability=capability,
        budget=budget,
        notes=(f"requirement-based routes; environment={spec.resource_environment}; "
               f"templates={sorted(set(template_used.values()))}; "
               f"budget={budget} of cost_all={cost_all} (no raise)"),
        tags=(spec.resource_environment, "D2V2", *spec.tags),
    )
