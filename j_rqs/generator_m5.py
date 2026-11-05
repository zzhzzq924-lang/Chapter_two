"""M5 controlled instance family (experimental; the D1-D5 generator is untouched).

One process class ``rS`` is turned into a controlled *shared purchase*:

* exactly one qualifiable machine ``mS`` for ``rS`` (fast, one-off cost);
* exactly ``substitution_machines`` eligible machines for ``rS`` (slower alternatives);
* only a controlled subset of jobs keeps ``mS`` in their option lists -- the
  *potential sharing* of the purchased pair;
* every other recipe, route, machine, operation count and the absolute budget are
  inherited unchanged from one base D2V2/D3D5 instance.

Side effects that must be reported, not hidden: the option count of ``rS`` operations
changes, and the processing time of ``mS`` is rescaled to 0.45x the fastest existing
option so that the purchase has a real speed value.  All other times are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

from .generator_d3d5 import D3D5Spec
from .generator_d3d5_v2 import generate_d3d5_instance
from .model import CapabilitySet, IppsInstance, Job, Operation, Route


@dataclass(frozen=True, slots=True)
class M5Spec:
    instance_id: str
    seed: int
    num_jobs: int
    num_machines: int = 8
    sharing_fraction: float = 1.0          # 0.25 / 0.5 / 1.0 of the rS-using jobs
    substitution_machines: int = 2         # eligible slow machines for rS
    base_time_range: tuple[int, int] = (10, 35)


def _base_spec(spec: M5Spec) -> D3D5Spec:
    return D3D5Spec(
        instance_id=f"BASE_{spec.instance_id}", seed=spec.seed,
        num_jobs=spec.num_jobs, num_machines=spec.num_machines,
        features_per_job=(2, 3), routes_per_job=4, eligible_count=(1, 2),
        spare_capability_share=0.6, cost_spread=0.4, mode="D5",
        bottleneck_concentration=0.35, specialist_share=0.6,
        time_heterogeneity=0.4, resource_environment="moderate",
        base_time_range=spec.base_time_range,
    )


def _recipe_jobs(instance: IppsInstance) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                out.setdefault(op.recipe_id, set()).add(job.job_id)
    return out


def generate_m5_instance(spec: M5Spec) -> tuple[IppsInstance, dict]:
    base = generate_d3d5_instance(_base_spec(spec))
    jobs_of = _recipe_jobs(base)
    candidates = [
        (len(jobs_of[r]), r) for r in jobs_of
        if len(jobs_of[r]) >= 2
        and base.capability.qualifiable_costs(r)
    ]
    if not candidates:
        raise ValueError(f"{spec.instance_id}: no recipe is shared by >=2 jobs")
    _count, rS = max(candidates)

    rS_ops = [
        (job, route, op)
        for job in base.jobs for route in job.routes for op in route.operations
        if op.recipe_id == rS
    ]
    mean_time: dict[int, list[int]] = {}
    for _job, _route, op in rS_ops:
        for machine_id, value in op.times:
            mean_time.setdefault(machine_id, []).append(value)
    averages = {m: sum(v) / len(v) for m, v in mean_time.items()}
    qualifiable = set(base.capability.qualifiable_costs(rS))
    ms_pool = [m for m in averages if m in qualifiable] or sorted(qualifiable)
    mS = min(ms_pool, key=lambda m: (averages.get(m, 1e9), m))
    cost = int(base.qualification_cost(rS, mS))
    if cost <= 0:
        raise ValueError(f"{spec.instance_id}: rS={rS} has no qualifiable machine")

    pool = sorted((m for m in averages if m != mS),
                  key=lambda m: (-averages[m], m))          # slowest alternatives first
    eligible = pool[: max(1, spec.substitution_machines)]
    global_mean = sum(averages.values()) / len(averages) if averages else 20.0

    by_job: dict[int, list[tuple[Route, Operation]]] = {}
    for job, route, op in rS_ops:
        by_job.setdefault(job.job_id, []).append((route, op))
    ordered_jobs = sorted(by_job)
    keep = max(2, int(round(spec.sharing_fraction * len(ordered_jobs))))
    shared_jobs = set(ordered_jobs[:min(keep, len(ordered_jobs))])

    new_jobs: list[Job] = []
    for job in base.jobs:
        routes = []
        for route in job.routes:
            ops = []
            for op in route.operations:
                if op.recipe_id != rS:
                    ops.append(op)
                    continue
                existing = dict(op.times)
                floor = min(existing.values())
                times = []
                for machine_id in eligible:
                    times.append((machine_id, existing.get(
                        machine_id, max(1, int(round(1.3 * global_mean))))))
                if job.job_id in shared_jobs:
                    times.append((mS, max(1, int(round(0.45 * floor)))))
                if not times:
                    raise ValueError(f"{spec.instance_id}: rS op would have no machine")
                ops.append(Operation(op.index, op.recipe_id, tuple(sorted(times))))
            routes.append(Route(route.route_id, tuple(ops), route.label))
        new_jobs.append(Job(job.job_id, tuple(routes)))

    eligible_map = dict(base.capability.eligible)
    qualifiable_map = {rid: dict(costs) for rid, costs in
                       ((r.recipe_id, base.capability.qualifiable_costs(r.recipe_id))
                        for r in base.recipes)}
    eligible_map[rS] = frozenset(eligible)
    qualifiable_map[rS] = {mS: cost}

    capability = CapabilitySet(
        eligible={rid: frozenset(v) for rid, v in eligible_map.items()},
        qualifiable={rid: dict(v) for rid, v in qualifiable_map.items()},
    )
    return IppsInstance(
        instance_id=spec.instance_id, jobs=tuple(new_jobs), machines=base.machines,
        recipes=base.recipes, capability=capability, budget=base.budget,
        notes=(f"M5 controlled pair rS={rS} mS=M{mS} cost={cost} "
               f"potential_sharing={len(shared_jobs)}/{len(ordered_jobs)} "
               f"eligible_alternatives={sorted(eligible)} base={base.instance_id}"),
        tags=("M5", f"S{spec.sharing_fraction}", f"B{spec.substitution_machines}"),
    ), {
        "base_instance": base.instance_id, "shared_recipe": rS, "paid_machine": mS,
        "pair_cost": cost, "potential_sharing_jobs": sorted(shared_jobs),
        "rS_jobs": ordered_jobs, "eligible_alternatives": sorted(eligible),
        "budget": base.budget,
        "budget_share_of_qualifiable_cost": round(
            base.budget / max(1, sum(sum(c.values()) for c in qualifiable_map.values())), 3),
        "rS_ops": len(rS_ops), "side_effects": [
            "option count of rS operations changed",
            "mS processing time rescaled to 0.45x fastest existing option",
            "only one qualifiable machine remains for rS"],
    }
