"""Shared chromosome decoder for the GA and VNS baselines.

The decoder is deliberately solver-free.  A chromosome contains route choices,
machine preferences, and priority keys.  Decoding performs a deterministic
earliest-feasible insertion while maintaining one global recovery set.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Mapping

from .recovery_model import OperationKey, RecoveryInstance, RecoverySolution


@dataclass
class Individual:
    route_gene: dict[int, int]
    machine_gene: dict[tuple[int, str, int], tuple[int, ...]]
    priority_gene: dict[OperationKey, float]
    start_gene: dict[OperationKey, int] | None = None

    def clone(self) -> "Individual":
        return Individual(dict(self.route_gene), dict(self.machine_gene), dict(self.priority_gene), dict(self.start_gene) if self.start_gene is not None else None)


def encode_solution(instance: RecoveryInstance, solution: RecoverySolution) -> Individual:
    """Create a phenotype-preserving chromosome for an existing solution."""
    route_gene={job.job_id: next(i for i,r in enumerate(job.routes) if r.route_id==solution.route_of_job[job.job_id]) for job in instance.jobs}
    machine_gene={}; priority_gene={}
    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                key=(job.job_id,route.route_id,op.index); options=list(op.machines)
                if key in solution.assignment:
                    m=solution.assignment[key]; options=[m]+[x for x in options if x!=m]
                    priority_gene[key]=float(solution.starts[key])
                else:
                    priority_gene[key]=float(op.index)
                machine_gene[key]=tuple(options)
    return Individual(route_gene,machine_gene,priority_gene,{k:int(v) for k,v in solution.starts.items()})


def random_individual(instance: RecoveryInstance, rng: random.Random,
                      seed_solution: RecoverySolution | None = None) -> Individual:
    route_gene: dict[int, int] = {}
    machine_gene: dict[tuple[int, str, int], tuple[int, ...]] = {}
    priority_gene: dict[OperationKey, float] = {}
    for job in instance.jobs:
        chosen = seed_solution.route_of_job.get(job.job_id) if seed_solution else None
        route_gene[job.job_id] = next((i for i, r in enumerate(job.routes) if r.route_id == chosen), rng.randrange(len(job.routes)))
        for route in job.routes:
            for op in route.operations:
                key = (job.job_id, route.route_id, op.index)
                machines = list(op.machines)
                rng.shuffle(machines)
                if seed_solution and key in seed_solution.assignment:
                    m = seed_solution.assignment[key]
                    machines = [m] + [x for x in machines if x != m]
                machine_gene[key] = tuple(machines)
                priority_gene[key] = rng.random()
                if seed_solution and key in seed_solution.starts:
                    priority_gene[key] = float(seed_solution.starts[key]) / 100000.0
    return Individual(route_gene, machine_gene, priority_gene)


def _insert_time(intervals: list[tuple[int, int]], earliest: int, duration: int) -> int:
    t = max(0, int(earliest))
    for start, end in sorted(intervals):
        if t + duration <= start:
            return t
        if t < end:
            t = end
    return t


def decode(instance: RecoveryInstance, individual: Individual) -> RecoverySolution | None:
    routes = {job.job_id: job.routes[individual.route_gene[job.job_id] % len(job.routes)].route_id for job in instance.jobs}
    if individual.start_gene is not None:
        assignment={}
        starts={}
        recovered=set()
        for job in instance.jobs:
            route=job.route(routes[job.job_id])
            for op in route.operations:
                key=(job.job_id,route.route_id,op.index)
                machines=individual.machine_gene.get(key,op.machines)
                if not machines: return None
                assignment[key]=machines[0]
                if key not in individual.start_gene: return None
                starts[key]=int(individual.start_gene[key])
                pair=(op.category_id,assignment[key])
                if instance.is_recoverable(*pair) and not instance.is_currently_qualified(*pair): recovered.add(pair)
        ends=[starts[k]+instance.job(k[0]).route(k[1]).operation(k[2]).processing_time(m) for k,m in assignment.items()]
        candidate=RecoverySolution(routes,frozenset(recovered),assignment,starts,max(ends) if ends else 0,len(recovered),"metaheuristic_decoder")
        from .recovery_validation import validate_recovery_solution
        if validate_recovery_solution(instance, candidate):
            return None
        return candidate
    pending: set[OperationKey] = set()
    pred: dict[OperationKey, set[OperationKey]] = {}
    for job in instance.jobs:
        route = job.route(routes[job.job_id])
        for op in route.operations:
            key = (job.job_id, route.route_id, op.index)
            pending.add(key)
            pred[key] = {(job.job_id, route.route_id, a) for a, b in route.precedence_pairs if b == op.index}
    assignment: dict[OperationKey, int] = {}
    starts: dict[OperationKey, int] = {}
    recovered: set[tuple[str, int]] = set()
    intervals: dict[int, list[tuple[int, int]]] = {}
    job_intervals: dict[int, list[tuple[int, int]]] = {}
    while pending:
        ready = [k for k in pending if pred[k].issubset(assignment)]
        if not ready:
            return None
        ready.sort(key=lambda k: (individual.priority_gene.get(k, 0.0), k))
        scheduled = False
        for key in ready:
            job_id, route_id, idx = key
            op = instance.job(job_id).route(route_id).operation(idx)
            options = individual.machine_gene.get(key, op.machines)
            ordered = [m for m in options if m in op.machines]
            ordered += [m for m in op.machines if m not in ordered]
            choice = None
            for machine in ordered:
                if not instance.has_basic_capability(machine, op.category_id):
                    continue
                pair = (op.category_id, machine)
                if instance.is_currently_qualified(*pair):
                    choice = (machine, pair, False); break
                if instance.is_recoverable(*pair) and (pair in recovered or len(recovered) < instance.recovery_limit):
                    choice = (machine, pair, True); break
            if choice is None:
                continue
            machine, pair, needs_recovery = choice
            if needs_recovery:
                recovered.add(pair)
            earliest = max((starts[p] + instance.job(p[0]).route(p[1]).operation(p[2]).processing_time(assignment[p]) for p in pred[key]), default=0)
            duration = op.processing_time(machine)
            occupied = list(intervals.setdefault(machine, []))
            occupied.extend(job_intervals.setdefault(job_id, []))
            start = _insert_time(occupied, earliest, duration)
            assignment[key] = machine; starts[key] = start; intervals[machine].append((start, start + duration)); pending.remove(key); scheduled = True
            job_intervals[job_id].append((start, start + duration))
            break
        if not scheduled:
            return None
    ends = [starts[k] + instance.job(k[0]).route(k[1]).operation(k[2]).processing_time(assignment[k]) for k in assignment]
    cmax = max(ends) if ends else 0
    return RecoverySolution(routes, frozenset(recovered), assignment, starts, cmax, len(recovered), "metaheuristic_decoder")


def signature(solution: RecoverySolution | None) -> tuple:
    if solution is None:
        return (None,)
    return (tuple(sorted(solution.route_of_job.items())), tuple(sorted(solution.assignment.items())), tuple(sorted(solution.starts.items())), tuple(sorted(solution.recovered)))
