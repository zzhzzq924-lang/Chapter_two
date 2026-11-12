"""Variable-neighborhood search baseline sharing the GA decoder."""
from __future__ import annotations
import random,time
from .metaheuristic_decoder import Individual,decode,random_individual,signature
from .recovery_model import RecoveryInstance,RecoverySolution
from .recovery_validation import validate_recovery_solution

def _key(s): return (s.reported_makespan,s.reported_recovery_count)

def _neighbor(ind, instance, rng, kind):
    x=ind.clone()
    x.start_gene = None
    active_keys=[k for k in x.machine_gene if instance.job(k[0]).routes[x.route_gene[k[0]]].route_id==k[1]]
    if kind==1:
        j=rng.choice(list(x.route_gene)); x.route_gene[j]=rng.randrange(len(instance.job(j).routes))
    elif kind==2:
        k=rng.choice(list(x.machine_gene)); m=list(x.machine_gene[k]); rng.shuffle(m); x.machine_gene[k]=tuple(m)
    elif kind==3:
        a,b=rng.sample(list(x.priority_gene),2); x.priority_gene[a],x.priority_gene[b]=x.priority_gene[b],x.priority_gene[a]
    elif kind==4:
        # Qualification-focused move: for an operation using a recoverable
        # pair, move an already-used/current qualification to the front and
        # demote a new recovery candidate.  This is not a random permutation.
        candidates=[]
        for k in active_keys:
            machines=x.machine_gene[k]
            op=instance.job(k[0]).route(k[1]).operation(k[2])
            recoverable=[m for m in machines if instance.is_recoverable(op.category_id,m)]
            if recoverable: candidates.append((k,recoverable))
        if candidates:
            k,recoverable=rng.choice(candidates); machines=list(x.machine_gene[k]); target=rng.choice(recoverable); machines.remove(target); machines.insert(0,target)
            if tuple(machines)==ind.machine_gene[k] and len(machines)>1: machines=[machines[-1]]+machines[:-1]
            x.machine_gene[k]=tuple(machines)
        else:
            # Keep the neighbourhood non-empty on instances whose currently
            # selected chromosome has no recoverable option.
            k=rng.choice(active_keys); machines=list(x.machine_gene[k]);
            if len(machines)>1: machines=[machines[-1]]+machines[:-1]
            x.machine_gene[k]=tuple(machines)
    else:
        # Joint move changes route, machine preference, and precedence key.
        j=rng.choice(list(x.route_gene)); x.route_gene[j]=rng.randrange(len(instance.job(j).routes))
        active2=[k for k in x.machine_gene if instance.job(k[0]).routes[x.route_gene[k[0]]].route_id==k[1]]
        k=rng.choice(active2); m=list(x.machine_gene[k]); rng.shuffle(m); x.machine_gene[k]=tuple(m)
        a,b=rng.sample(active2,2); x.priority_gene[a],x.priority_gene[b]=x.priority_gene[b],x.priority_gene[a]
    return x

def run_vns(instance: RecoveryInstance, initial_solution: RecoverySolution, *, time_limit_s:float=180.0, seed:int=0, max_candidates:int=20)->dict:
    rng=random.Random(seed); started=time.perf_counter(); current=initial_solution; best=initial_solution; best_key=_key(best); trace=[]; attempts=successes=shakes=local_iters=accepted=updates=0; neighborhood=1; per_attempts={str(k):0 for k in range(1,6)}; per_successes={str(k):0 for k in range(1,6)}; candidate_total=feasible_total=0; decoded=set()
    while time.perf_counter()-started<time_limit_s:
        shakes+=1; from .metaheuristic_decoder import encode_solution; base=encode_solution(instance,current); k=neighborhood; improved=False
        for _ in range(max_candidates):
            if time.perf_counter()-started>=time_limit_s: break
            attempts+=1; per_attempts[str(k)]+=1; candidate_total+=1; cand=decode(instance,_neighbor(base,instance,rng,k)); local_iters+=1
            if cand is None or validate_recovery_solution(instance,cand): continue
            feasible_total+=1; decoded.add(signature(cand))
            if _key(cand)<_key(current):
                current=cand; successes+=1; accepted+=1; per_successes[str(k)]+=1; improved=True
                if _key(cand)<best_key:
                    best,best_key=cand,_key(cand); updates+=1; trace.append({"time_s":time.perf_counter()-started,"cmax":best_key[0],"recovery_count":best_key[1],"neighborhood":k})
                break
        neighborhood=1 if improved else (neighborhood%5)+1
    return {"status":"FEASIBLE","solution":best,"elapsed_s":time.perf_counter()-started,"iterations":shakes,"neighborhood_attempts":attempts,"neighborhood_successes":successes,"shake_count":shakes,"local_search_iterations":local_iters,"accepted_improvements":accepted,"best_updates":updates,"candidate_total":candidate_total,"feasible_candidates":feasible_total,"candidate_feasible_rate":feasible_total/candidate_total if candidate_total else 0.0,"unique_decoded_solutions":len(decoded),"per_neighborhood_attempts":per_attempts,"per_neighborhood_successes":per_successes,"trace":trace,"config":{"time_limit_s":time_limit_s,"seed":seed,"max_candidates":max_candidates}}
