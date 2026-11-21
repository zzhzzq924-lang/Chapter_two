import hashlib
import json
import unittest
from pathlib import Path

from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph


ROOT = Path(__file__).parents[1] / "work" / "zenodo_ipps_case"


class ZenodoIPPSCaseTests(unittest.TestCase):
    def test_structure_roundtrip_and_graph(self):
        instance_path = ROOT / "data" / "case_instance.json"
        graph_path = ROOT / "data" / "knowledge_graph.json"
        instance = load_instance(instance_path)
        core = instance.instance
        graph = ProcessKnowledgeGraph.load_json(graph_path)
        self.assertEqual(core.instance_id, "ZENODO_IPPS_5JOB_MACH8_B1")
        self.assertEqual(len(core.jobs), 5)
        self.assertEqual(len(core.machines), 8)
        self.assertEqual(core.recovery_limit, 1)
        self.assertEqual(instance_hash(core), json.loads((ROOT / "reports" / "instance_validation.json").read_text(encoding="utf-8"))["instance_hash"])
        self.assertGreater(len(graph.nodes), 0)
        self.assertGreater(len(graph.edges), 0)
        self.assertEqual(graph.metadata["origin"], "instance_snapshot")

    def test_source_files_are_present_and_hash_manifest_is_stable(self):
        payload = json.loads((ROOT / "data" / "original_operations.json").read_text(encoding="utf-8"))
        self.assertEqual(set(payload["jobs"]), {"1", "2", "3", "4", "5"})
        self.assertEqual(sum(len(v) for v in payload["jobs"].values()), 61)
        for item in payload["source_manifest"]:
            path = ROOT / "source_pdfs" / item["file"]
            self.assertTrue(path.exists(), item["file"])
            self.assertEqual(hashlib.md5(path.read_bytes()).hexdigest(), item["md5"])


if __name__ == "__main__":
    unittest.main()
