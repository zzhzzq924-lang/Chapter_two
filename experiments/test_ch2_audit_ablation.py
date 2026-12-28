"""Adapter tests only: no CP-SAT or ALNS runs."""
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent))
import ch2_audit_ablation as d

class AdapterTests(unittest.TestCase):
    def test_sample_standard_deviation(self):
        rows=[dict(family='Z',instance_id='Z9',algorithm='NoJoint',cmax_seconds=x,nrec=1,validation_ok=True) for x in [1,2,3]]
        self.assertEqual(d.metric_summary(rows)[0]['std_cmax_s'],1)

    def test_missing_not_invented(self):
        row=d.normal({'scenario':'Z9','algorithm':'nojoint','seed':101},Path('missing'),1,'Z')
        self.assertIsNone(row['cmax']);self.assertIsNone(row['nrec']);self.assertIsNone(row['validation_ok'])

    def test_exclusive_success_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'run.json';d.json_write(p,{'original':1},True)
            with self.assertRaises(FileExistsError):d.json_write(p,{'original':2},True)
            self.assertEqual(d.read(p),{'original':1})

    def test_only_operator_config_changes(self):
        from j_rqs.kg_alns_b2_random_cpsat_40cases import _config
        c=_config('KG-ALNS-B2',101);n=dataclasses.replace(c,enabled_operators=c.enabled_operators[:-1])
        a=dataclasses.asdict(c);b=dataclasses.asdict(n)
        self.assertEqual([k for k in a if a[k]!=b[k]],['enabled_operators'])
        self.assertTrue(n.compute_associations)

    def test_historical_preflight_all_40_no_solve(self):
        _,rich,_=d.historical();states=d.preflight(rich)
        self.assertEqual(len(states),40)
        self.assertEqual({s['seed'] for s in states},set(d.SEEDS))

    def test_missing_config_blocks(self):
        with self.assertRaisesRegex(ValueError,'Missing full B2'):
            d.preflight({})

    def test_lex_comparison_and_partial_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            d.json_write(out/'audit_records.json',[dict(family='M',instance_id=d.MIDS[0],algorithm='KG-ALNS-B2',seed=101,cmax=10,cmax_seconds=10,nrec=1,validation_ok=True)])
            def candidate(c,n):
                return dict(instance_id=d.MIDS[0],seed=101,cmax=c,recovery_count=n,elapsed_s=1,validation_ok=True)
            with patch.object(d,'completed',return_value=[candidate(10,2)]):d.summarize(out)
            self.assertEqual(d.read(out/'summary.json')['counts']['完整算法胜'],1)
            with patch.object(d,'completed',return_value=[]):d.summarize(out)
            self.assertEqual(d.read(out/'summary.json')['counts']['无法配对'],40)

if __name__=='__main__':unittest.main(verbosity=2)
