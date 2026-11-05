"""D3 (strong bottleneck competition) and D5 (comprehensive) instance generators.

Both build on the D2V2 process-validity core (requirement-based finishing equivalence,
plan templates, declared job templates) and add **controlled supply-side competition**:

* ``bottleneck_concentration``: the fraction of process classes whose *declared* machine
  set is narrowed to a single machine, so demand concentrates on few resources;
* ``specialist_share``: the proportion of narrow-capability machines (lathe / mill / drill
  / grinder) versus multi-capability machining centres;
* ``eligible_count``: how many already-qualified machines each class starts with;
* ``spare_capability_share``: the fraction of classes that keep an *activatable* spare
  machine, i.e. where a qualification payment can relieve the bottleneck;
* ``time_heterogeneity``: how different the processing times of one class are across
  machines.

Competition is therefore created only by *demand versus declared capability*; no route's
Cmax is edited and no particular solution is preferred anywhere in the generator.
Capability declarations come from :mod:`j_rqs.process_catalogue`, so a machine only has
the (family, feature_class) pairs that are explicitly approved for its type.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route
from .process_catalogue import (
    APPROVED_CLASSES,
    MACHINE_TYPE_CLASSES,
    TYPE_FAMILY_FACTOR,
    classes_of,
    declared_pairs,
    families_of,
    grade_of,
)
from .generator_features_v2 import (
    FEATURES_V2,
    GRADE_TIME,
    JOB_TEMPLATES,
    acceptable_finishing_classes,
    order_operations,
    plan_templates,
)

SPECIALIST_TYPES = ("LATHE", "MILL", "DRILL", "GRINDER")
GENERAL_TYPE = "MC"
FAMILY_BASE_COST = {"TURNING": 4, "MILLING": 5, "DRILLING": 3, "GRINDING": 7}


@dataclass(frozen=True, slots=True)
class D3D5Spec:
    instance_id: str
    mode: str = "D3"                            # D3 | D5
    seed: int = 0
    num_jobs: int = 4
    num_machines: int = 6
    features_per_job: tuple[int, int] = (2, 3)
    routes_per_job: int = 4
    bottleneck_concentration: float = 0.6
    specialist_share: float = 0.6
    eligible_count: tuple[int, int] = (1, 2)
    spare_capability_share: float = 0.5
    time_heterogeneity: float = 0.35
    cost_spread: float = 0.4
    machine_independent_share: float = 0.25
    budget_absolute: int | None = None
    resource_environment: str = "moderate"
    base_time_range: tuple[int, int] = (10, 40)


def build_fleet(spec: D3D5Spec) -> tuple[Machine, ...]:
    """Specialist/general mix with *explicit* capability declarations."""
    total = spec.num_machines
    # Process coverage is guaranteed: at least one lathe, mill, grinder and drill must exist
    # whenever the fleet is large enough, otherwise features whose only acceptable finishing
    # class is e.g. GRINDING/ROT_F could not be produced at all.  ``specialist_share`` then
    # controls how many *additional* narrow machines are added on top of that minimum.
    required = ["LATHE", "MILL", "GRINDER", "DRILL"][: max(1, min(4, total - 1))] if total > 1 else ["LATHE"]
    requested = int(round(spec.specialist_share * total))
    n_specialists = max(len(required), min(requested, total - 1))
    specialists = list(required)
    index = 0
    while len(specialists) < n_specialists:
        specialists.append(SPECIALIST_TYPES[index % len(SPECIALIST_TYPES)])
        index += 1
    types = specialists[:n_specialists] + [GENERAL_TYPE] * (total - n_specialists)
    machines = []
    for index, machine_type in enumerate(types, start=1):
        machines.append(
            Machine(
                machine_id=index,
                name=f"M{index}({machine_type})",
                machine_type=machine_type,
                capable_families=families_of(machine_type),
                supported_feature_classes=classes_of(machine_type),
                cost_factor=2 if machine_type == GENERAL_TYPE else 1,
                declared_classes=declared_pairs(machine_type),
            )
        )
    return tuple(machines)


def class_machine_map(machines: tuple[Machine, ...], spec: D3D5Spec,
                      rng: random.Random) -> dict[str, list[int]]:
    """Which machines declare each approved class, after bottleneck narrowing."""
    natural: dict[str, list[int]] = {}
    for class_id in sorted(APPROVED_CLASSES):
        family, cls = class_id.split("/")
        natural[class_id] = [m.machine_id for m in machines
                             if (family, cls) in m.declared_classes]
    mapping: dict[str, list[int]] = {}
    for class_id, options in natural.items():
        if not options:
            continue
        if rng.random() < spec.bottleneck_concentration:
            # concentrate demand: only one machine declares this class
            keep = [options[0]]
            if rng.random() < spec.spare_capability_share and len(options) > 1:
                spare = options[-1]
                if spare not in keep:
                    keep.append(spare)
            mapping[class_id] = keep
        else:
            mapping[class_id] = list(options)
    return mapping


def _recipe_id(class_id: str) -> str:
    family, cls = class_id.split("/")
    return f"{family[:3]}_{cls}"


def generate_d3d5_instance(spec: D3D5Spec) -> IppsInstance:
    rng = random.Random(spec.seed)
    machines = build_fleet(spec)
    mapping = class_machine_map(machines, spec, rng)
    allowed = set(mapping)

    # machines whose declarations are narrowed by the bottleneck map
    machines = tuple(
        Machine(
            machine_id=m.machine_id, name=m.name, machine_type=m.machine_type,
            capable_families=frozenset(
                f for c in mapping for f, _x in [c.split("/")] if m.machine_id in mapping[c]
            ) or m.capable_families,
            supported_feature_classes=frozenset(
                cls for c in mapping for _f, cls in [c.split("/")] if m.machine_id in mapping[c]
            ) or m.supported_feature_classes,
            cost_factor=m.cost_factor,
            declared_classes=frozenset(
                tuple(c.split("/")) for c in mapping if m.machine_id in mapping[c]
            ),
        )
        for m in machines
    )
    empty = [m.machine_id for m in machines if not m.declared_classes]
    if empty:
        raise ValueError(
            f"{spec.instance_id}: machines {empty} ended up with no declared class; "
            "reduce bottleneck_concentration or increase num_machines"
        )

    class_rng = {c: random.Random(f"{spec.seed}|{c}") for c in sorted(allowed)}
    machine_independent = {
        c: class_rng[c].random() < spec.machine_independent_share for c in sorted(allowed)
    }

    def time_factor(machine: Machine, class_id: str) -> float:
        grade = grade_of(class_id)
        if machine_independent[class_id]:
            return GRADE_TIME[grade]
        base = TYPE_FAMILY_FACTOR[machine.machine_type].get(class_id.split("/")[0])
        if base is None:
            return 0.0
        jitter = 1.0 + spec.time_heterogeneity * class_rng[class_id].uniform(-1.0, 1.0)
        return base * GRADE_TIME[grade] * max(0.2, jitter)

    def operation_time(machine: Machine, class_id: str, base: int) -> int:
        factor = time_factor(machine, class_id)
        return 0 if factor <= 0 else max(1, int(round(base * factor)))

    # ---- jobs / routes -----------------------------------------------------------------
    jobs: list[Job] = []
    templates = {}
    for job_id in range(1, spec.num_jobs + 1):
        count = rng.randint(*spec.features_per_job)
        features = rng.sample(FEATURES_V2, count)
        space: list[list[tuple[str, ...]]] = []
        for feature in features:
            plans = [p for p in plan_templates(feature, allowed)
                     if all(class_id in mapping for class_id in p)]
            if not plans:
                raise ValueError(f"{feature.feature_id}: no legal plan under the bottleneck map")
            keep = rng.randint(1, min(3, len(plans)))
            if keep < len(plans):
                plans = rng.sample(plans, keep)
            space.append(sorted(plans))
        combos = list(itertools.product(*space))
        rng.shuffle(combos)
        chosen = combos[: max(1, min(spec.routes_per_job, len(combos)))]
        template = rng.choice(JOB_TEMPLATES)
        templates[job_id] = template
        routes = []
        for route_index, combo in enumerate(chosen, start=1):
            sequence = order_operations(list(combo), template)
            ops = []
            for position, class_id in enumerate(sequence, start=1):
                base = rng.randint(*spec.base_time_range)
                times = []
                for machine_id in mapping[class_id]:
                    value = operation_time(machines[machine_id - 1], class_id, base)
                    if value > 0:
                        times.append((machine_id, value))
                if not times:
                    raise ValueError(f"{class_id}: no machine can process it")
                ops.append(Operation(index=position, recipe_id=_recipe_id(class_id),
                                     times=tuple(times)))
            routes.append(Route(route_id=f"R{route_index}", operations=tuple(ops),
                                label=f"job{job_id}-{template}-R{route_index}"))
        jobs.append(Job(job_id=job_id, routes=tuple(routes)))

    used = sorted({op.recipe_id for job in jobs for route in job.routes
                   for op in route.operations})
    rid_to_class = {_recipe_id(c): c for c in sorted(allowed)}
    recipes = tuple(
        Recipe(recipe_id=rid, family=rid_to_class[rid].split("/")[0],
               feature_class=rid_to_class[rid].split("/")[1],
               description=f"process class {rid_to_class[rid]}")
        for rid in used
    )

    # ---- qualification layer -----------------------------------------------------------
    rng_cost = random.Random(spec.seed * 104729 + 7)
    eligible: dict[str, frozenset[int]] = {}
    qualifiable: dict[str, dict[int, int]] = {}
    rule_mix = (("fastest", 0.40), ("tie", 0.25), ("middle", 0.20), ("slowest", 0.15))
    for rid in used:
        class_id = rid_to_class[rid]
        options = mapping[class_id]
        ordered = sorted(options, key=lambda mid: (
            time_factor(machines[mid - 1], class_id) or 9.9, mid))
        r = class_rng[class_id]
        if spec.resource_environment == "abundant":
            primary = list(ordered)
        else:
            draw = r.random()
            acc, rule = 0.0, "fastest"
            for name, weight in rule_mix:
                acc += weight
                if draw <= acc:
                    rule = name
                    break
            count = r.randint(*spec.eligible_count)
            if spec.resource_environment == "scarce":
                count = max(0, count - 1)
            if rule == "slowest":
                pool = list(reversed(ordered))
            elif rule == "middle":
                pool = ordered[len(ordered) // 2:] + ordered[: len(ordered) // 2]
            else:
                pool = ordered
            primary = pool[: max(0, min(count, len(pool)))]
            if len(ordered) > 1 and r.random() < 0.35 and len(primary) < len(ordered):
                extra = next((m for m in ordered if m not in primary), None)
                if extra is not None:
                    primary.append(extra)
        eligible[rid] = frozenset(primary)
        spread = 1.0 + spec.cost_spread * rng_cost.uniform(-1.0, 1.0)
        costs = {}
        for machine_id in ordered:
            if machine_id in primary:
                continue
            if r.random() > spec.spare_capability_share and spec.mode == "D3":
                continue        # declared but not offered for qualification
            machine = machines[machine_id - 1]
            family = class_id.split("/")[0]
            costs[machine_id] = max(1, int(round(
                (FAMILY_BASE_COST[family] * machine.cost_factor + 3) * spread)))
        qualifiable[rid] = costs

    capability = CapabilitySet(eligible=eligible, qualifiable=qualifiable)
    cost_all = sum(sum(c.values()) for c in qualifiable.values())
    budget = (int(spec.budget_absolute) if spec.budget_absolute is not None
              else int(round(0.4 * cost_all)))
    budget = max(0, min(budget, cost_all))
    return IppsInstance(
        instance_id=spec.instance_id, jobs=tuple(jobs), machines=machines,
        recipes=recipes, capability=capability, budget=budget,
        notes=(f"mode={spec.mode} environment={spec.resource_environment} "
               f"concentration={spec.bottleneck_concentration} "
               f"specialist_share={spec.specialist_share} "
               f"heterogeneity={spec.time_heterogeneity} "
               f"budget={budget} of cost_all={cost_all} (no raise)"),
        tags=(spec.mode, spec.resource_environment),
    )
