"""Variable-neighborhood search baseline sharing the GA decoder."""
from __future__ import annotations
import random,time
from .metaheuristic_decoder import Individual,decode,random_individual,signature
from .recovery_model import RecoveryInstance,RecoverySolution
from .recovery_validation import validate_recovery_solution

def _key(s): return (s.reported_makespan,s.reported_recovery_count)

def _neighbor(ind, instance, rng, kind):
    x=ind.clone()
    if kind==1:
        j=rng.choice(list(x.route_gene)); x.route_gene[j]=rng.randrange(len(instance.job(j).routes))
    elif kind==2:
        k=rng.choice(list(x.machine_gene)); m=list(x.machine_gene[k]); rng.shuffle(m); x.machine_gene[k]=tuple(m)
    elif kind==3:
        a,b=rng.sample(list(x.priority_gene),2); x.priority_gene[a],x.priority_gene[b]=x.priority_gene[b],x.priority_gene[a]
    elif kind==4:
        k=rng.choice(list(x.machine_gene)); m=list(x.machine_gene[k]); rng.shuffle(m); x.machine_gene[k]=tuple(m)
    else:
        j=rng.choice(list(x.route_gene)); x.route_gene[j]=rng.randrange(len(instance.job(j).routes));
        k=rng.choice(list(x.machine_gene)); m=list(x.machine_gene[k]); rng.shuffle(m); x.machine_gene[k]=tuple(m)
    return x

def run_vns(instance: RecoveryInstance, initial_solution: RecoverySolution, *, time_limit_s:float=180.0, seed:int=0, max_candidates:int=20)->dict:
    rng=random.Random(seed); started=time.perf_counter(); current=initial_solution; best=initial_solution; best_key=_key(best); trace=[]; attempts=successes=shakes=local_iters=accepted=updates=0; neighborhood=1
    while time.perf_counter()-started<time_limit_s:
        shakes+=1; base=random_individual(instance,rng,current)
        improved=False
        for kind in range(1,6):
            neighborhood_attempts=0
            for _ in range(max_candidates):
                if time.perf_counter()-started>=time_limit_s: break
                neighborhood_attempts+=1; attempts+=1; cand=decode(instance,_neighbor(base,instance,rng,kind)); local_iters+=1
                if cand is None or validate_recovery_solution(instance,cand): continue
                if _key(cand)<_key(current):
                    current=cand; successes+=1; accepted+=1; improved=True
                    if _key(cand)<best_key:
                        best,best_key=cand,_key(cand); updates+=1; trace.append({"time_s":time.perf_counter()-started,"cmax":best_key[0],"recovery_count":best_key[1],"neighborhood":kind})
                    break
            if improved: break
        if not improved: neighborhood=(neighborhood%5)+1
    return {"status":"FEASIBLE","solution":best,"elapsed_s":time.perf_counter()-started,"iterations":shakes,"neighborhood_attempts":attempts,"neighborhood_successes":successes,"shake_count":shakes,"local_search_iterations":local_iters,"accepted_improvements":accepted,"best_updates":updates,"unique_decoded_solutions":1,"trace":trace,"config":{"time_limit_s":time_limit_s,"seed":seed,"max_candidates":max_candidates}}
