import unittest
import random
from j_rqs.ga_scheduler import GAConfig
from j_rqs.metaheuristic_decoder import random_individual, decode, signature, encode_solution
from j_rqs.phase5_generator import load_instance
from j_rqs.phase5_experiments import load_shared_initial
from j_rqs.kg_alns_b2_random_cpsat_40cases import INPUT_ROOT
from j_rqs.recovery_validation import validate_recovery_solution
from j_rqs.vns_scheduler import _neighbor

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

    def test_reencode_preserves_solution_semantics(self):
        ind=encode_solution(self.bundle.instance,self.initial)
        sol=decode(self.bundle.instance,ind)
        self.assertIsNotNone(sol)
        self.assertFalse(validate_recovery_solution(self.bundle.instance,sol))
        self.assertEqual(sol.route_of_job,self.initial.route_of_job)
        self.assertEqual(sol.assignment,self.initial.assignment)
        self.assertEqual(sol.recovered,self.initial.recovered)
        self.assertEqual((sol.reported_makespan,sol.reported_recovery_count),(self.initial.reported_makespan,self.initial.reported_recovery_count))

    def test_ga_elite_encoder_keeps_reference(self):
        ind=encode_solution(self.bundle.instance,self.initial)
        self.assertIsNotNone(ind.start_gene)
        decoded=decode(self.bundle.instance,ind)
        self.assertEqual(decoded.route_of_job,self.initial.route_of_job)
        self.assertEqual(decoded.assignment,self.initial.assignment)
        self.assertEqual(decoded.starts,self.initial.starts)
        self.assertEqual(decoded.recovered,self.initial.recovered)

    def test_n2_and_n4_are_distinct_operations(self):
        ind=random_individual(self.bundle.instance,random.Random(4),self.initial)
        n2=_neighbor(ind,self.bundle.instance,random.Random(5),2)
        n4=_neighbor(ind,self.bundle.instance,random.Random(5),4)
        self.assertTrue(n2.machine_gene != n4.machine_gene or n2.priority_gene != n4.priority_gene or n2.route_gene != n4.route_gene)

    def test_n5_changes_multiple_gene_layers(self):
        ind=random_individual(self.bundle.instance,random.Random(6),self.initial)
        n5=_neighbor(ind,self.bundle.instance,random.Random(7),5)
        changed=sum([n5.route_gene!=ind.route_gene,n5.machine_gene!=ind.machine_gene,n5.priority_gene!=ind.priority_gene])
        self.assertGreaterEqual(changed,2)

if __name__=='__main__': unittest.main()
