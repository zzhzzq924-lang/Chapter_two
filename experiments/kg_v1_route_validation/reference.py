"""Independent oracle: raw tables, exhaustive finish choices, Boolean matrices.

Does not import the graph, route solver, production checks or candidate objects.
"""
from itertools import product


def reach(vertices, arcs):
    matrix = {a: {b: (a, b) in arcs for b in vertices} for a in vertices}
    for k in vertices:
        for a in vertices:
            if matrix[a][k]:
                for b in vertices:
                    if matrix[k][b]:
                        matrix[a][b] = True
    return {(a, b) for a in vertices for b in vertices if matrix[a][b]}


def enumerate_reference(data):
    methods = data["methods"]
    features = data["features"]
    machines = data["machines"]
    deps = {(p, m) for m, spec in methods.items() for p in spec["requires"]}
    if any(p not in methods for p, m in deps):
        raise ValueError("unresolved dependency")
    transitive = reach(methods, deps)
    signatures = set()
    # Enumerate declared alternatives before checking grades, without KG filtering.
    for picks in product(*(spec["choices"] for spec in features.values())):
        chosen = dict(zip(features, picks))
        rows, edges = {}, set()
        for f, m in chosen.items():
            req, finish = features[f], methods[m]
            if finish["grade"] > req["grade"] or finish["surface"] > req["surface"]:
                break
            tasks = {m} | {p for p, v in transitive if v == m}
            for t in tasks:
                step = methods[t]
                if step["kind"] != req["kind"] or step["material"] not in ("", req["material"]):
                    break
                cat = step["category"]
                resources = []
                for k, capability in machines.items():
                    state = capability.get(cat)
                    duration = step["times"].get(k)
                    if state in ("A", "H") and duration and duration > 0:
                        resources.append((k, duration, state == "A", state == "H"))
                if not resources:
                    break
                rows[f, t] = (f, t, cat, tuple(sorted(resources)))
            else:
                edges.update(((f, u), (f, v)) for u, v in deps if v in tasks)
                continue
            break
        else:
            mixed = {t for f, t in rows}
            if any({a, b} <= mixed for a, b in data["conflicts"]):
                continue
            edges.update((u, v) for u in rows for v in rows if (u[1], v[1]) in data["before"])
            closure = reach(rows, edges)
            if not any(a == b for a, b in closure):
                signatures.add((tuple(sorted(chosen.items())), tuple(sorted(rows.values())),
                                tuple(sorted(closure))))
    return signatures


def compare(kg, ref):
    tp, fp, fn = len(kg & ref), len(kg - ref), len(ref - kg)
    return dict(kg_valid_routes=len(kg), reference_valid_routes=len(ref), TP=tp, FP=fp, FN=fn,
                precision=tp / len(kg) if kg else None, recall=tp / len(ref) if ref else None,
                F1=2 * tp / (len(kg) + len(ref)) if kg or ref else None,
                exact_set_match=kg == ref)
