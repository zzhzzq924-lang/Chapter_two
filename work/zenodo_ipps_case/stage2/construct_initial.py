"""Deterministic-ECT-Initial constructor; no solver is called."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from j_rqs.recovery_model import RecoveryInstance, RecoverySolution
from j_rqs.recovery_validation import validate_recovery_solution, recompute_recovery_metrics


def construct_initial(instance: RecoveryInstance) -> RecoverySolution:
    routes = {}
    for job in instance.jobs:
        eligible = []
        for route in job.routes:
            if instance.route_has_a_usable_option(route, allow_recovery=False):
                load = sum(min(op.processing_time(m) for m in instance.usable_machines(op, allow_recovery=False)) for op in route.operations)
                eligible.append((load, route.route_id, route))
        if not eligible:
            raise ValueError(f"J{job.job_id}: no route executable with current qualifications")
        routes[job.job_id] = min(eligible, key=lambda x: (x[0], x[1]))[2]

    machine_end = {m.machine_id: 0 for m in instance.machines}
    job_end = {j.job_id: 0 for j in instance.jobs}
    finished = {}
    assignment = {}
    starts = {}
    remaining = {(j.job_id, op.index) for j in instance.jobs for op in routes[j.job_id].operations}
    while remaining:
        candidates = []
        for job_id, index in sorted(remaining):
            route = routes[job_id]; op = route.operation(index)
            preds = [a for a,b in route.precedence_pairs if b == index]
            if any((job_id, p) not in finished for p in preds):
                continue
            pred_end = max((finished[(job_id,p)] for p in preds), default=0)
            machines = [m for m in instance.usable_machines(op, allow_recovery=False)]
            for machine_id in machines:
                start = max(machine_end[machine_id], job_end[job_id], pred_end)
                end = start + op.processing_time(machine_id)
                candidates.append((end, start, job_id, index, machine_id))
        if not candidates:
            raise ValueError("selected route DAG has no ready operation")
        end, start, job_id, index, machine_id = min(candidates, key=lambda x: (x[0],x[2],x[3],x[4]))
        route_id = routes[job_id].route_id; key=(job_id,route_id,index)
        assignment[key]=machine_id; starts[key]=start; finished[(job_id,index)]=end
        machine_end[machine_id]=end; job_end[job_id]=end; remaining.remove((job_id,index))
    makespan=max(finished.values(), default=0)
    solution=RecoverySolution({j:routes[j].route_id for j in routes}, frozenset(), assignment, starts, makespan, 0, "Deterministic-ECT-Initial")
    issues=validate_recovery_solution(instance,solution)
    if issues: raise ValueError("initial solution invalid: " + "; ".join(f"{x.code}:{x.detail}" for x in issues))
    return solution


if __name__ == "__main__":
    from j_rqs.phase5_generator import load_instance
    p=Path(__file__).parents[1]/"data"/"case_instance.json"; i=load_instance(p).instance; s=construct_initial(i)
    print({"instance_id":i.instance_id,"cmax":recompute_recovery_metrics(i,s)[0],"recovery_count":len(s.recovered),"routes":dict(s.route_of_job),"source":s.source})
