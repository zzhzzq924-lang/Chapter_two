"""Corrected D3/D5 instance builder (qualification layer first, then routes).

Every operation's machine option list is exactly ``eligible ∪ qualifiable`` for its process
class, which is what the model requires -- so the qualification layer must be computed
before the routes are materialised.  Fleet construction and the bottleneck map live in
:mod:`j_rqs.generator_d3d5`.
"""

from __future__ import annotations

import itertools
import random

from .model import CapabilitySet, IppsInstance, Job, Machine, Operation, Recipe, Route
from .process_catalogue import GRADE_BY_CLASS, TYPE_FAMILY_FACTOR
from .generator_d3d5 import (
    D3D5Spec,
    FAMILY_BASE_COST,
    build_fleet,
    class_machine_map,
)
from .generator_features_v2 import (
    FEATURES_V2,
    GRADE_TIME,
    JOB_TEMPLATES,
    order_operations,
    plan_templates,
)


def _recipe_id(class_id: str) -> str:
    family, cls = class_id.split("/")
    return f"{family[:3]}_{cls}"


def generate_d3d5_instance(spec: D3D5Spec) -> IppsInstance:
    rng = random.Random(spec.seed)
    fleet = build_fleet(spec)
    mapping = class_machine_map(fleet, spec, rng)

    # Bottleneck narrowing can leave a machine with no class at all.  Every machine keeps
    # its primary capability instead of being silently dropped (machine ids must stay
    # contiguous), and the repair is counted so it can be reported.
    repaired: list[int] = []
    for machine in fleet:
        if any(machine.machine_id in machines_list for machines_list in mapping.values()):
            continue
        primary = None
        for family, cls in sorted(machine.declared_classes):
            candidate = f"{family}/{cls}"
            if candidate in mapping:
                primary = candidate
                break
        if primary is None:
            raise ValueError(
                f"{spec.instance_id}: machine {machine.machine_id} ({machine.machine_type}) "
                "declares no approved class")
        mapping[primary] = sorted(set(mapping[primary]) | {machine.machine_id})
        repaired.append(machine.machine_id)

    # narrow each machine's declarations to the bottleneck map
    machines = tuple(
        Machine(
            machine_id=m.machine_id,
            name=m.name,
            machine_type=m.machine_type,
            capable_families=frozenset(
                c.split("/")[0] for c in mapping if m.machine_id in mapping[c]
            ),
            supported_feature_classes=frozenset(
                c.split("/")[1] for c in mapping if m.machine_id in mapping[c]
            ),
            cost_factor=m.cost_factor,
            declared_classes=frozenset(
                tuple(c.split("/")) for c in mapping if m.machine_id in mapping[c]
            ),
        )
        for m in fleet
    )
    empty = [m.machine_id for m in machines if not m.declared_classes]
    if empty:
        raise ValueError(
            f"{spec.instance_id}: machines {empty} declare no class at all; lower "
            "bottleneck_concentration or raise num_machines"
        )
    allowed = set(mapping)

    class_rng = {c: random.Random(f"{spec.seed}|{c}") for c in sorted(allowed)}
    machine_independent = {
        c: class_rng[c].random() < spec.machine_independent_share for c in sorted(allowed)
    }

    def time_factor(machine: Machine, class_id: str) -> float:
        grade = GRADE_BY_CLASS[class_id]
        if machine_independent[class_id]:
            return GRADE_TIME[grade]
        scale = TYPE_FAMILY_FACTOR[machine.machine_type].get(class_id.split("/")[0])
        if scale is None:
            return 0.0
        jitter = 1.0 + spec.time_heterogeneity * class_rng[class_id].uniform(-1.0, 1.0)
        return scale * GRADE_TIME[grade] * max(0.2, jitter)

    def operation_time(machine: Machine, class_id: str, base: int) -> int:
        factor = time_factor(machine, class_id)
        return 0 if factor <= 0 else max(1, int(round(base * factor)))

    # ---- qualification layer for every class (routes are built afterwards) -------------
    rule_mix = (("fastest", 0.40), ("tie", 0.25), ("middle", 0.20), ("slowest", 0.15))
    rng_cost = random.Random(spec.seed * 104729 + 7)
    eligible: dict[str, frozenset[int]] = {}
    qualifiable: dict[str, dict[int, int]] = {}
    declared_not_offered: dict[str, list[int]] = {}
    for class_id in sorted(allowed):
        rid = _recipe_id(class_id)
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
                mid = len(ordered) // 2
                pool = ordered[mid:] + ordered[:mid]
            else:
                pool = ordered
            primary = pool[: max(0, min(count, len(pool)))]
        eligible[rid] = frozenset(primary)
        spread = 1.0 + spec.cost_spread * rng_cost.uniform(-1.0, 1.0)
        costs: dict[int, int] = {}
        skipped: list[int] = []
        for machine_id in ordered:
            if machine_id in primary:
                continue
            if spec.mode == "D3" and r.random() > spec.spare_capability_share:
                skipped.append(machine_id)      # declared but not offered for qualification
                continue
            machine = machines[machine_id - 1]
            family = class_id.split("/")[0]
            costs[machine_id] = max(1, int(round(
                (FAMILY_BASE_COST[family] * machine.cost_factor + 3) * spread)))
        qualifiable[rid] = costs
        declared_not_offered[rid] = skipped

    # ---- jobs / routes (option list = eligible ∪ qualifiable) --------------------------
    def plan_usable(plan: tuple[str, ...]) -> bool:
        return all(
            _recipe_id(c) in eligible
            and (eligible[_recipe_id(c)] or qualifiable[_recipe_id(c)])
            for c in plan
        )

    producible = [f for f in FEATURES_V2
                  if any(plan_usable(p) for p in plan_templates(f, allowed))]
    dropped_features = [f.feature_id for f in FEATURES_V2 if f not in producible]
    if not producible:
        raise ValueError(f"{spec.instance_id}: no feature is producible in this fleet")

    jobs: list[Job] = []
    templates: dict[int, str] = {}
    for job_id in range(1, spec.num_jobs + 1):
        count = min(rng.randint(*spec.features_per_job), len(producible))
        features = rng.sample(producible, count)
        space: list[list[tuple[str, ...]]] = []
        for feature in features:
            plans = [p for p in plan_templates(feature, allowed) if plan_usable(p)]
            if not plans:
                raise ValueError(
                    f"{feature.feature_id}: no legal plan has a usable machine")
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
                rid = _recipe_id(class_id)
                option_machines = sorted(set(eligible[rid]) | set(qualifiable[rid]))
                base = rng.randint(*spec.base_time_range)
                times = []
                for machine_id in option_machines:
                    value = operation_time(machines[machine_id - 1], class_id, base)
                    if value > 0:
                        times.append((machine_id, value))
                if not times:
                    raise ValueError(f"{class_id}: no usable machine")
                ops.append(Operation(index=position, recipe_id=rid, times=tuple(times)))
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
    capability = CapabilitySet(
        eligible={rid: eligible[rid] for rid in used},
        qualifiable={rid: qualifiable[rid] for rid in used},
    )
    cost_all = sum(sum(c.values()) for c in capability.qualifiable.values())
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
               f"budget={budget} of cost_all={cost_all} (no raise); "
               f"declared-not-offered classes={sum(1 for v in declared_not_offered.values() if v)}; "
               f"repaired machines={repaired}; dropped features={dropped_features}"),
        tags=(spec.mode, spec.resource_environment),
    )
