"""KG-V1 contract tests. No ALNS or optimization calls."""
import unittest
from dataclasses import replace

from experiments.kg_v1_route_validation.cases import cases
from experiments.kg_v1_route_validation.engine import generate, convert, validate
from experiments.kg_v1_route_validation.reference import enumerate_reference, compare
from experiments.kg_v1_route_validation.checks import interventions, tests as edge_checks
from j_rqs.route_reasoning import generate_candidate_routes
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph


class RouteValidationTests(unittest.TestCase):
    def setUp(self):
        self.inputs = cases()

    def test_reference(self):
        for name, d in self.inputs.items():
            with self.subTest(name=name):
                self.assertEqual(set(generate(d)["accepted"]), enumerate_reference(d))

    def test_old_generator_on_compatible_subset(self):
        for name in ("KG01", "KG02", "KG03", "KG04"):
            out = generate(self.inputs[name])
            old = generate_candidate_routes(out["graph"], out["rules"], out["job"],
                                            register_in_graph=False)
            self.assertEqual(old.semantic_signatures(), {sig[1:] for sig in out["accepted"]})

    def test_blade_labels_and_qualifications(self):
        result = generate(self.inputs["KG02"])
        for i, method in enumerate(["A", "B"], 1):
            row = result["routes"][i-1]
            self.assertEqual(row["route"], f"P1{i}")
            self.assertEqual([o["id"] for o in row["operations"]],
                             [f"O1{i}{j}" for j in range(1, 5)])
            self.assertEqual([o["method_id"] for o in row["operations"]],
                             ["D", method+"0", method, "R"])
            self.assertIn([f"O1{i}2", f"O1{i}3"], row["dag"])
        g = ProcessKnowledgeGraph.from_dict(result["graph"].to_dict())
        self.assertTrue(g.qualification_status("r3", 1)["a"])
        for r, k in [("r3", 2), ("r1", 3)]:
            self.assertEqual(g.qualification_status(r, k)["state"], "RECOVERABLE")

    def test_counterexamples(self):
        for t in edge_checks(self.inputs):
            with self.subTest(test=t["test_id"]):
                self.assertTrue(t["passed"], t)

    def test_interventions(self):
        rows, _ = interventions(self.inputs)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(row["passed"] for row in rows))
        self.assertNotIn("A0", self.inputs["KG02"]["methods"]["B0"]["requires"])

    def test_missing_precondition(self):
        self.inputs["KG02"]["methods"]["B"]["requires"].append("absent")
        with self.assertRaisesRegex(ValueError, "unknown prerequisite"):
            generate(self.inputs["KG02"])

    def test_recursive_precondition(self):
        self.inputs["KG02"]["methods"]["B0"]["requires"].append("B")
        with self.assertRaisesRegex(ValueError, "prerequisite cycle"):
            generate(self.inputs["KG02"])

    def test_false_order(self):
        r = generate(self.inputs["KG03"])
        c, path = next(iter(r["accepted"].values()))
        added = (path.operations[1].key, path.operations[2].key)
        fake = replace(path, precedences=path.precedences+(added,))
        self.assertIn("UNSUPPORTED_EXTRA_ORDER", validate(r["graph"], c, fake)["rule"])

    def test_empty(self):
        d = self.inputs["KG01"]
        d["features"]["F11"]["grade"] = 1
        a = compare(set(generate(d)["accepted"]), enumerate_reference(d))
        self.assertEqual(a["TP"], 0)
        self.assertTrue(a["exact_set_match"])
        for key in ("precision", "recall", "F1"):
            self.assertIsNone(a[key])

    def test_equal_counts_are_not_equal_sets(self):
        a = compare({1, 2}, {2, 3})
        self.assertFalse(a["exact_set_match"])
        self.assertEqual((a["FP"], a["FN"], a["F1"]), (1, 1, 0.5))

    def test_round_trip(self):
        for n, d in self.inputs.items():
            r = generate(d)
            self.assertEqual(len(convert(n, r)["mapping"]), len(r["routes"]))

    def test_material_filter(self):
        d = self.inputs["KG01"]
        d["methods"]["D"]["material"] = "铝"
        result = generate(d)
        self.assertEqual(result["trace"]["options"]["F11"], ["R"])

    def test_first_failure_accounting(self):
        r = generate(self.inputs["KG05"])
        m = r["metrics"]
        self.assertEqual(m["unique_candidates"], m["valid_routes"] +
                         sum(v for k, v in m.items() if k.startswith("rejected_by_")))
        self.assertTrue(any(len([e for e in c["errors"].values() if e]) > 1
                            for c in r["trace"]["candidates"]))
