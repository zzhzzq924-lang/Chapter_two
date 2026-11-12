"""Solver-free genetic algorithm baseline using :mod:`metaheuristic_decoder`."""
from __future__ import annotations
from dataclasses import dataclass
import random, time
from .metaheuristic_decoder import Individual, decode, random_individual, signature, encode_solution
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

@dataclass(frozen=True)
class GAConfig:
    time_limit_s: float = 180.0
    population_size: int = 40
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.80
    route_mutation_probability: float = 0.12
    machine_mutation_probability: float = 0.12
    priority_mutation_probability: float = 0.15
    qualification_mutation_probability: float = 0.10
    seed: int = 0

def _key(instance, sol):
    return (sol.reported_makespan, sol.reported_recovery_count)

def _mutate(ind, instance, rng, cfg):
    ind.reference_solution = None
    n = 0
    for j in ind.route_gene:
        if rng.random() < cfg.route_mutation_probability:
            ind.route_gene[j] = rng.randrange(len(instance.job(j).routes)); n += 1
    for key, machines in list(ind.machine_gene.items()):
        if rng.random() < cfg.machine_mutation_probability:
            m = list(machines); rng.shuffle(m); ind.machine_gene[key] = tuple(m); n += 1
        if rng.random() < cfg.qualification_mutation_probability:
            op=instance.job(key[0]).route(key[1]).operation(key[2]); m=list(ind.machine_gene[key])
            qualified=[x for x in m if instance.is_currently_qualified(op.category_id,x)]
            recoverable=[x for x in m if instance.is_recoverable(op.category_id,x)]
            target=(recoverable or qualified)
            if target:
                chosen=rng.choice(target); m.remove(chosen); m.insert(0,chosen); ind.machine_gene[key]=tuple(m); n += 1
    for key in ind.priority_gene:
        if rng.random() < cfg.priority_mutation_probability:
            ind.priority_gene[key] = rng.random(); n += 1
    return n

def _cross(a, b, instance, rng):
    child = a.clone()
    child.reference_solution = None
    for j in child.route_gene:
        if rng.random() < .5: child.route_gene[j] = b.route_gene[j]
    for k in child.machine_gene:
        if rng.random() < .5: child.machine_gene[k] = b.machine_gene[k]
    for k in child.priority_gene:
        if rng.random() < .5: child.priority_gene[k] = b.priority_gene[k]
    return child

def run_ga(instance: RecoveryInstance, initial_solution: RecoverySolution, config: GAConfig) -> dict:
    rng = random.Random(config.seed); started = time.perf_counter(); trace=[]
    population=[random_individual(instance,rng,initial_solution)] + [random_individual(instance,rng) for _ in range(config.population_size-1)]
    best=initial_solution; best_key=_key(instance,best); best_individual=encode_solution(instance,initial_solution); generations=0; crossovers=mutations=updates=0; decoded=set(); feasible=0; candidate_total=0
    while time.perf_counter()-started < config.time_limit_s:
        scored=[]
        for ind in population:
            if time.perf_counter()-started >= config.time_limit_s: break
            sol=decode(instance,ind)
            candidate_total += 1
            if sol is None: continue
            issues=validate_recovery_solution(instance,sol)
            if issues: continue
            feasible += 1; decoded.add(signature(sol)); scored.append(( _key(instance,sol), ind, sol))
            if _key(instance,sol) < best_key:
                best,best_key=sol,_key(instance,sol); best_individual=encode_solution(instance,sol); updates+=1; trace.append({"time_s":time.perf_counter()-started,"cmax":best_key[0],"recovery_count":best_key[1],"generation":generations})
        if not scored: break
        scored.sort(key=lambda x:x[0]); elites=[best_individual.clone()]+[x[1].clone() for x in scored[:max(0,config.elite_count-1)]]
        def select(): return min((rng.choice(scored) for _ in range(config.tournament_size)), key=lambda x:x[0])[1]
        new=elites
        while len(new)<config.population_size and time.perf_counter()-started < config.time_limit_s:
            a,b=select(),select(); child=_cross(a,b,instance,rng) if rng.random()<config.crossover_probability else a.clone(); crossovers += 1; mutations += _mutate(child,instance,rng,config); new.append(child)
        population=new; generations += 1
    elapsed=time.perf_counter()-started
    return {"status":"FEASIBLE" if best else "NO_SOLUTION","solution":best,"elapsed_s":elapsed,"iterations":generations,"generations":generations,"crossover_count":crossovers,"mutation_count":mutations,"candidate_total":candidate_total,"feasible_offspring":feasible,"feasible_offspring_rate":(feasible/candidate_total if candidate_total else 0.0),"unique_genotypes":len({signature(decode(instance,i)) for i in population if decode(instance,i)}),"unique_decoded_solutions":len(decoded),"best_updates":updates,"trace":trace,"config":config.__dict__}
