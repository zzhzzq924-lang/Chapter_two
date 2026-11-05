"""Process-capability association graph and shared-qualification dependency closure.

What kind of structure is this?
-------------------------------
It is a **typed, attributed bipartite-ish association graph** (a small heterogeneous graph):

* node types: job, route, operation instance, recipe (process class), machine, capability
  (machine, recipe) pair;
* edge types: ``has_route``, ``route_contains``, ``requires_recipe``, ``compatible_with``,
  ``qualified``/``qualifiable`` (capability state), ``scheduled_on`` (assignment),
  ``uses_capability`` (a scheduled operation actually consumes a capability).

It is *not* a knowledge graph: there is no ontology, no inference over axioms, no entity
resolution.  It is also not a general heterogeneous graph in the GNN sense -- it is a
lightweight adjacency structure used to answer reachability/closure queries.  Calling it an
"association graph" is therefore the accurate choice; "heterogeneous graph" would only be
justified if the structure were fed to a heterogeneous message-passing model, and
"knowledge graph" would be an overstatement.

The two relations that must never be conflated
---------------------------------------------
* **potential**: route ``p`` of job ``i`` *could* use capability ``(r, m)`` -- true for every
  machine in the route's option sets, regardless of the current schedule;
* **actual**: the current schedule *assigns* some executed operation to ``m`` with recipe
  ``r`` -- this is what makes the qualification necessary *now*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .model import IppsInstance, JointSolution


@dataclass(frozen=True, slots=True)
class CapabilityKey:
    recipe_id: str
    machine_id: int


@dataclass
class AssociationGraph:
    """Adjacency lists for the typed association graph."""

    job_routes: dict[int, set[str]] = field(default_factory=dict)
    route_ops: dict[tuple[int, str], set[tuple[int, str, int]]] = field(default_factory=dict)
    op_recipe: dict[tuple[int, str, int], str] = field(default_factory=dict)
    recipe_machines: dict[str, set[int]] = field(default_factory=dict)
    eligible: dict[str, set[int]] = field(default_factory=dict)
    qualifiable: dict[str, set[int]] = field(default_factory=dict)
    op_options: dict[tuple[int, str, int], set[int]] = field(default_factory=dict)
    # actual relations of one incumbent solution
    actual_uses: dict[CapabilityKey, set[tuple[int, str, int]]] = field(default_factory=dict)
    actual_capability_of_op: dict[tuple[int, str, int], CapabilityKey] = field(default_factory=dict)

    # ---- construction -----------------------------------------------------------------
    @classmethod
    def build(cls, instance: IppsInstance,
              solution: JointSolution | None = None) -> "AssociationGraph":
        graph = cls()
        for job in instance.jobs:
            graph.job_routes[job.job_id] = set(job.route_ids)
            for route in job.routes:
                ops = set()
                for op in route.operations:
                    key = (job.job_id, route.route_id, op.index)
                    ops.add(key)
                    graph.op_recipe[key] = op.recipe_id
                    graph.op_options[key] = set(op.machines)
                    graph.recipe_machines.setdefault(op.recipe_id, set()).update(op.machines)
                graph.route_ops[(job.job_id, route.route_id)] = ops
        for recipe in instance.recipes:
            graph.eligible[recipe.recipe_id] = set(
                instance.capability.eligible_machines(recipe.recipe_id))
            graph.qualifiable[recipe.recipe_id] = set(
                instance.capability.qualifiable_costs(recipe.recipe_id).keys())
        if solution is not None:
            for key, machine_id in solution.assignment.items():
                recipe_id = graph.op_recipe[key]
                capability = CapabilityKey(recipe_id, int(machine_id))
                graph.actual_uses.setdefault(capability, set()).add(key)
                graph.actual_capability_of_op[key] = capability
        return graph

    # ---- queries ----------------------------------------------------------------------
    def paid_capabilities_in_use(self, instance: IppsInstance,
                                 solution: JointSolution) -> dict[CapabilityKey, set[int]]:
        """Capabilities that are actually used **and** cost money (i.e. were purchased)."""
        out: dict[CapabilityKey, set[int]] = {}
        for capability, ops in self.actual_uses.items():
            if capability.machine_id in self.qualifiable.get(capability.recipe_id, set()):
                out[capability] = {key[0] for key in ops}
        return out

    def potential_route_users(self, instance: IppsInstance,
                              capability: CapabilityKey) -> dict[int, set[str]]:
        """Jobs/routes that *could* use the capability (potential relation)."""
        out: dict[int, set[str]] = {}
        for job in instance.jobs:
            for route in job.routes:
                for op in route.operations:
                    if op.recipe_id != capability.recipe_id:
                        continue
                    if capability.machine_id in op.machines:
                        out.setdefault(job.job_id, set()).add(route.route_id)
        return out

    def alternative_routes(self, instance: IppsInstance, job_id: int,
                           excluding: Mapping[int, str]) -> dict[str, dict]:
        """For one job, the other legal routes and what they would cost/need."""
        job = instance.job(job_id)
        current = excluding.get(job_id)
        out: dict[str, dict] = {}
        for route in job.routes:
            if route.route_id == current:
                continue
            by_recipe: dict[str, set[int]] = {}
            for op in route.operations:
                by_recipe.setdefault(op.recipe_id, set()).update(op.machines)
            needs_purchase = []
            for rid, machines in by_recipe.items():
                if instance.capability.eligible_machines(rid):
                    continue
                for machine_id in sorted(machines):
                    if machine_id in instance.capability.qualifiable_costs(rid):
                        needs_purchase.append((rid, machine_id))
            out[route.route_id] = {
                "operations": len(route.operations),
                "recipes": sorted(by_recipe),
                "min_total_time": sum(min(p for _m, p in op.times) for op in route.operations),
                "recipes_without_any_eligible_machine": sorted(
                    rid for rid in by_recipe if not instance.capability.eligible_machines(rid)),
                "potential_activation_pairs": needs_purchase,
            }
        return out


def dependency_closure(
    instance: IppsInstance,
    solution: JointSolution,
    capability: CapabilityKey,
    graph: AssociationGraph | None = None,
    max_jobs: int = 6,
    second_order: bool = True,
) -> dict:
    """Which jobs must be released together to make ``capability`` removable?

    First order: every job with an executed operation on that capability.
    Second order (optional): jobs that share *another* paid capability with a first-order
    job -- releasing only the first order could leave those shared capabilities stranded.
    The released set is capped at ``max_jobs`` so one highly shared capability cannot pull
    the whole shop into the neighbourhood.
    """
    graph = graph or AssociationGraph.build(instance, solution)
    actual = graph.actual_uses.get(capability, set())
    first_order = {key[0] for key in actual}
    released = set(first_order)
    expanded = False
    if second_order:
        paid = graph.paid_capabilities_in_use(instance, solution)
        for other, jobs in paid.items():
            if other == capability:
                continue
            if jobs & first_order:
                if len(released | jobs) <= max_jobs:
                    released |= jobs
                    expanded = True
    if len(released) > max_jobs:
        released = set(sorted(released)[:max_jobs])
    potential = graph.potential_route_users(instance, capability)
    offered = (instance.capability.eligible_machines(capability.recipe_id)
               | frozenset(instance.capability.qualifiable_costs(capability.recipe_id).keys()))
    return {
        "capability": {"recipe": capability.recipe_id, "machine": capability.machine_id},
        "purchase_cost": instance.qualification_cost(capability.recipe_id,
                                                    capability.machine_id),
        "actual_operations": len(actual),
        "actual_jobs": sorted(first_order),
        "released_jobs": sorted(released),
        "released_operations": sum(
            len(graph.route_ops[(job_id, solution.route_of_job[job_id])])
            for job_id in released),
        "second_order_expanded": expanded,
        "potential_jobs": sorted(potential),
        "potential_route_count": sum(len(v) for v in potential.values()),
        "machine_is_offered_for_qualification":
            capability.machine_id in instance.capability.qualifiable_costs(capability.recipe_id),
        "alternative_routes": {
            str(job_id): graph.alternative_routes(instance, job_id, solution.route_of_job)
            for job_id in sorted(released)},
        "released_variable_estimate": {
            "route_choice_vars": len(released),
            "assignment_pairs": sum(
                len(graph.route_ops[(job_id, rid)]) for job_id in released
                for rid in instance.job(job_id).route_ids),
        },
    }
