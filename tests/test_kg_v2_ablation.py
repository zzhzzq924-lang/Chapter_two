"""KG-V2 configuration isolation and actual repair smoke checks."""
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from j_rqs.kg_v2_ablation import (BASE_OPS, base_config, configs, load_case, verify, dump, behavior)
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.knowledge_neighborhoods import select_neighborhood, _schedule_only, _association_scores, FusionWeights
from j_rqs.decision_associations import analyze_decision_associations


class KGV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst, cls.graph, cls.initial = load_case("Z1")

    def test_exact_config_difference(self):
        c = configs()
        for name in ("Full", "NoJoint"):
            self.assertEqual({k for k in c[name] if c[name][k] != c["ALNS-Base"][k]},
                             {"compute_associations", "enabled_operators"})
        self.assertTrue(c["ALNS-Base"]["diversity_control_enabled"])
        self.assertEqual(c["ALNS-Base"]["adaptive_reward_mode"], "informative_reward")

    def test_schedule_scores_match_original_scheduling_fields(self):
        a = analyze_decision_associations(self.inst, self.initial, self.graph)
        _, scores = _schedule_only(self.inst, self.initial)
        old = _association_scores(self.inst, self.initial, a, FusionWeights())
        self.assertEqual([(s.job_id, s.critical_path, s.bottleneck) for s in old],
                         [(s.job_id, s.critical_path, s.bottleneck) for s in scores])

    def test_schedule_operators_without_knowledge(self):
        with patch("j_rqs.knowledge_neighborhoods._association_scores", side_effect=AssertionError("KG score")):
            for op in BASE_OPS:
                selection = select_neighborhood(op, self.inst, self.initial, None, size=3, seed=101)
                self.assertEqual(len(selection.selected_jobs), 3)

    def test_forbidden_operators_rejected(self):
        for op in ("qualification_shared", "recovery_budget", "fusion", "kg_joint"):
            with self.assertRaises(ValueError):
                KGALNSConfig(enabled_operators=(op,), compute_associations=False)

    def test_base_runs_existing_repair_without_knowledge(self):
        with patch("j_rqs.kg_alns.analyze_decision_associations", side_effect=AssertionError("KG analysis")), \
             patch("j_rqs.kg_alns.propose_joint_actions", side_effect=AssertionError("joint action")):
            result = run_kg_alns(self.inst, base_config(101, 2),
                                 initial_solution=self.initial, graph=None)
        verify(self.inst, result.best_solution)
        self.assertTrue(result.trace)
        for t in result.trace:
            self.assertIn(t["operator"], BASE_OPS)
            self.assertFalse(t["knowledge_analysis_enabled"])
            self.assertAlmostEqual(sum(t["operator_selection_probabilities"].values()), 1, places=5)
            released = t["released_decision_counts"]
            self.assertGreater(released["route_choice_variables"], 0)
            self.assertGreater(released["assignment_variables"], 0)
            self.assertGreater(released["released_qualification_variables"], 0)
            self.assertEqual(released["fixed_qualification_variables"], 0)
        self.assertGreater(behavior({"trace": list(result.trace)})["repair_calls"], 0)

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"result.json"
            dump(p, {"value": 1}, exclusive=True)
            with self.assertRaises(FileExistsError):
                dump(p, {"value": 2}, exclusive=True)

    def test_signed_rank_exact_and_zero_handling(self):
        from j_rqs.kg_v2_summary import wilcoxon
        self.assertEqual(wilcoxon([1, 2], [1, 2]), (0, 1.0))
        self.assertEqual(wilcoxon([2, 3], [1, 2]), (2, 0.5))
        self.assertEqual(wilcoxon([2, 2], [1, 3]), (2, 1.0))

    def test_missing_metrics_remain_unexposed(self):
        result = behavior({})
        self.assertIsNone(result["iterations"])
        self.assertIsNone(result["average_released_q"])

    def test_resume_json_roundtrip_and_report_commit(self):
        import json
        from j_rqs.kg_v2_ablation import resume_compatible
        old = {"environment": {"git_commit": "frozen", "python": "3.12",
               "source_sha256": {"j_rqs/kg_alns.py": "same", "j_rqs/kg_v2_ablation.py": "old"}},
               "configurations": {"operators": ("random",)}, "inputs": {"Z1": "hash"}}
        new = json.loads(json.dumps(old))
        new["environment"]["git_commit"] = "report"
        new["environment"]["source_sha256"]["j_rqs/kg_v2_ablation.py"] = "fixed"
        self.assertTrue(resume_compatible(old, new))
        new["environment"]["source_sha256"]["j_rqs/kg_alns.py"] = "changed"
        self.assertFalse(resume_compatible(old, new))
        new = json.loads(json.dumps(old))
        new["configurations"]["operators"] = ["random", "fusion"]
        self.assertFalse(resume_compatible(old, new))
        new = json.loads(json.dumps(old))
        new["inputs"]["Z1"] = "different"
        self.assertFalse(resume_compatible(old, new))


if __name__ == "__main__":
    unittest.main()
