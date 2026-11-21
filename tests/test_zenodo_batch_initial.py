import unittest
from pathlib import Path
from j_rqs.phase5_generator import load_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
import sys
sys.path.insert(0, str(Path(__file__).parents[1] / 'work' / 'zenodo_ipps_case' / 'stage2'))
from construct_initial import construct_initial

ROOT=Path(__file__).parents[1]/'work'/'zenodo_ipps_case'

class ZenodoBatchInitialTests(unittest.TestCase):
    def test_deterministic_five_job_initial(self):
        i=load_instance(ROOT/'data'/'case_instance.json').instance
        a=construct_initial(i); b=construct_initial(i)
        self.assertEqual(a.route_of_job,b.route_of_job); self.assertEqual(a.assignment,b.assignment); self.assertEqual(a.starts,b.starts)
        self.assertFalse(validate_recovery_solution(i,a)); self.assertEqual(a.recovered,frozenset())

    def test_batch_sizes_and_graphs(self):
        for n in (10,15):
            i=load_instance(ROOT/'batch_experiments'/f'zenodo_batch_{n}.json').instance
            s=construct_initial(i)
            self.assertEqual(len(i.jobs),n); self.assertFalse(validate_recovery_solution(i,s)); self.assertEqual(len(s.recovered),0)

if __name__=='__main__': unittest.main()
