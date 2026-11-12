import unittest
import random
from j_rqs.ga_scheduler import GAConfig
from j_rqs.metaheuristic_decoder import random_individual, decode, signature
from j_rqs.phase5_generator import load_instance
from j_rqs.phase5_experiments import load_shared_initial
from j_rqs.kg_alns_b2_random_cpsat_40cases import INPUT_ROOT
from j_rqs.recovery_validation import validate_recovery_solution

class GAVNSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=load_instance(INPUT_ROOT/'instances'/'KG_MED_M02.json')
        cls.initial=load_shared_initial(INPUT_ROOT/'initial_solutions'/'KG_MED_M02_seed101.json').solution
    def test_decoder_is_feasible(self):
        ind=random_individual(self.bundle.instance,random.Random(1),self.initial)
        sol=decode(self.bundle.instance,ind)
        self.assertIsNotNone(sol)
        self.assertFalse(validate_recovery_solution(self.bundle.instance,sol))
    def test_decoder_has_route_and_machine_genes(self):
        ind=random_individual(self.bundle.instance,random.Random(2),self.initial)
        self.assertEqual(len(ind.route_gene),self.bundle.instance.num_jobs)
        self.assertTrue(ind.machine_gene)
        self.assertTrue(ind.priority_gene)
    def test_config_defaults(self):
        self.assertEqual(GAConfig().population_size,40)
        self.assertEqual(GAConfig().crossover_probability,0.8)

if __name__=='__main__': unittest.main()
