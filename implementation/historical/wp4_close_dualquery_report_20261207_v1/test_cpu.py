#!/usr/bin/env python3
from pathlib import Path
import importlib.util,tempfile,unittest
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('close_report',HERE/'report.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
A=m.load_analyzer(HERE.parents[1])

def bank(success,reach=64):
    return [dict(cid='x',episode_id=f'e{i}',scene=f's{i%4}',init=f'i{i}',batch=i//16,lane=i%16,
        success=int(i<success),reach=int(i<reach),close_exposed=int(i<max(0,reach-1)),
        total_t=10,total_c=100,prefix_t=8,prefix_c=80,close_t=2 if i<reach else 0,
        close_c=20 if i<reach else 0,failed_stage=7 if i>=success else -1)for i in range(64)]
Q=[dict(query_id=f'd{d}_c{c}',duration_budget=d,contact_budget=c,pmin=.5)
   for d in (5000,548)for c in (100,200,300)]
class Checks(unittest.TestCase):
    def test_joint_failure_mass_stays_in_denominator(self):
        rows=bank(16);rows[63]['total_t']=999;rows[63]['total_c']=999
        v=A.metrics(rows,Q)
        self.assertEqual(v['joint/d5000_c100'],.25)
        self.assertGreater(v['all_mean_total_t'],10)
    def test_frozen_route_is_not_reselected_from_val(self):
        groups={'orig':bank(40),'continue':bank(30),'fast':bank(50),'gentle':bank(45)}
        v=m.summarize(groups,Q,{q['query_id']:'continue'for q in Q},'orig',A,replicates=8)
        row=v['query_rows'][0]
        self.assertEqual(row['selected_combination_id'],'continue')
        self.assertEqual(row['selected_count'],30)
        self.assertEqual(row['selected_minus_original'],-10/64)
        self.assertIsNone(row['original_p05_feasibility_choice'])
        self.assertEqual(row['primary_family_bonferroni_interval']['confidence'],1-.05/3)
        self.assertIsNone(v['query_rows'][3]['primary_family_bonferroni_interval'])
    def test_zero_action_entries_and_no_entry_undefined(self):
        v=A.metrics(bank(0,0),Q);self.assertIsNone(m.counts(v)['conditional_success'])
        v=A.metrics(bank(1,2),Q);c=m.counts(v)
        self.assertEqual(c['actual_entry_count'],2)
        self.assertEqual(c['zero_action_entry_count'],1)
        self.assertEqual(c['conditional_success'],.5)
        summary=m.entry_summaries(bank(1,2),A)
        self.assertEqual(summary['all_actual_entries']['close_t']['n'],2)
        self.assertEqual(summary['successful_entries_only']['close_t']['n'],1)
    def test_missing_inspect_only_no_output(self):
        with tempfile.TemporaryDirectory()as t:
            p=Path(t);v=m.inspect(p)
            self.assertTrue(v['missing']);self.assertFalse(v['outcomes_read'])
            self.assertEqual(list(p.iterdir()),[])
if __name__=='__main__':unittest.main()
