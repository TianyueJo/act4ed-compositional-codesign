"""Synthetic fixtures only; never load actual calibration/VAL outcomes."""
from pathlib import Path
import copy,importlib.util,unittest
sp=importlib.util.spec_from_file_location('wp4_close_cpu',Path(__file__).with_name('analyze.py'))
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
Q=[dict(query_id='fixed',duration_budget=4,contact_budget=6,pmin=.5)]

def fixture(native=False):
    cid='c';episodes=[];stages=[];handoffs=[];scenarios=[]
    for lane in range(16):
        eid=f'100:{lane}:0:0';scenarios.append(dict(lane=lane,build_config_name=f's{lane}',init_config_name=f'i{lane}'))
        def stage(k,t,c,completed):
            name='close'if native else ('navigate','open','navigate','pick','navigate','place','navigate','close')[k]
            stages.append(dict(split='calibration',combination_id=cid,episode_id=eid,stage_id=k,
                               stage_type=name,duration_steps=t,contact_cost=c,completed=completed))
        success=lane==0
        if native:
            t,c=1,2;stage(0,t,c,success)
        elif lane in (0,2,3):
            stage(6,2,3,True)
            handoffs.append(dict(combination_id=cid,repeat=0,lane=lane,stage=6,next_stage=7,
                reset_between_skills=False,total_duration_steps=2,total_contact_cost=3,
                robot_qvel=[0,1],tcp_pose=[1,2,3,1,0,0,0]))
            if lane==0:stage(7,1,2,True);t,c=3,5
            elif lane==2:stage(7,5,8,False);t,c=7,11
            else:t,c=2,3
        else:stage(1,4,6,False);t,c=4,6
        episodes.append(dict(split='calibration',combination_id=cid,episode_id=eid,
                             success=int(success),duration_steps=t,contact_cost=c,failed_stage=-1 if success else 1))
    return dict(combination_id=cid,repeat=0,episodes=episodes,stages=stages,handoffs=handoffs),scenarios

class CPU(unittest.TestCase):
    def test01_full_denominator_and_conditional_denominator(self):
        c,s=fixture();r=m.records_from_commit(c,s,0,0)
        v=m.metrics(r,Q)
        self.assertEqual(v['success'],1/16);self.assertEqual(v['reach'],3/16)
        self.assertEqual(v['conditional_close_success'],1/3)
        self.assertEqual(v['close_control_exposure'],2/16)
        self.assertEqual(v['joint/fixed'],1/16)
        self.assertAlmostEqual(v['success'],v['reach']*v['conditional_close_success'])

    def test02_reach_with_zero_Close_actions_preserved(self):
        c,s=fixture();r=m.records_from_commit(c,s,0,0);row=r[3]
        self.assertEqual((row['reach'],row['close_exposed'],row['close_t'],row['prefix_t']),(1,0,0,2))

    def test03_missing_failure_stage_cost_refused(self):
        c,s=fixture();c['stages']=[x for x in c['stages']if not(x['episode_id'].split(':')[1]=='2'and x['stage_id']==7)]
        with self.assertRaisesRegex(ValueError,'resources do not close'):m.records_from_commit(c,s,0,0)

    def test04_entry_telemetry_and_resource_mismatch_refused(self):
        c,s=fixture();c['handoffs'].pop()
        with self.assertRaisesRegex(ValueError,'Entry handoff'):m.records_from_commit(c,s,0,0)
        c,s=fixture();c['handoffs'][0]['total_contact_cost']=0
        with self.assertRaisesRegex(ValueError,'Prefix handoff'):m.records_from_commit(c,s,0,0)

    def test05_duplicate_and_foreign_stage_refused(self):
        c,s=fixture();c['stages'].append(copy.deepcopy(c['stages'][0]))
        with self.assertRaisesRegex(ValueError,'Duplicate'):m.records_from_commit(c,s,0,0)
        c,s=fixture();c['stages'][0]['stage_type']='pick'
        with self.assertRaisesRegex(ValueError,'Wrong stage type'):m.records_from_commit(c,s,0,0)

    def test06_empty_conditional_is_undefined_not_zero(self):
        c,s=fixture();rows=m.records_from_commit(c,s,0,0)
        rows=[r for r in rows if not r['reach']]
        v=m.metrics(rows,Q);self.assertIsNone(v['conditional_close_success'])
        b=m.cluster_intervals({'o':rows,'v':copy.deepcopy(rows)},Q,'scene',20,5,'o')
        self.assertEqual(b['estimates']['o']['conditional_close_success']['valid_replicates'],0)
        self.assertIsNone(b['estimates']['o']['conditional_close_success']['percentile95'])

    def test07_native_failure_costs_and_joint_distribution_denominator(self):
        c,s=fixture(True);rows=m.records_from_commit(c,s,None,0,True)
        self.assertEqual(len(rows),16);self.assertEqual(sum(r['success']for r in rows),1)
        self.assertEqual(m.metrics(rows,[])['all_mean_close_c'],2)
        native=[dict(success=1,close_t=1,close_c=1),dict(success=0,close_t=7,close_c=9)]
        chain=[dict(success=1,close_t=1,close_c=1)]
        v=m.joint_cdf_discrepancy(native,chain)
        self.assertEqual(v['distance'],{'success':.5,'failure':.5})
        self.assertIsNone(m.joint_cdf_discrepancy(native,[])['distance'])

    def test08_cluster_resampling_preserves_candidate_pairing(self):
        c,s=fixture();rows=m.records_from_commit(c,s,0,0)
        groups={'o':rows,'v':copy.deepcopy(rows)}
        for cluster in ('scene','batch'):
            b=m.cluster_intervals(groups,Q,cluster,30,8,'o')
            self.assertEqual(b['difference_vs_original']['v']['success']['percentile95'],[0,0])
        changed=copy.deepcopy(rows);changed[0]['scene']='other'
        with self.assertRaisesRegex(ValueError,'cluster support'):
            m.cluster_intervals({'o':rows,'v':changed},Q,'scene',2,8,'o')

    def test09_frozen_pmin_not_lowered_and_invalid_resources_refused(self):
        c,s=fixture();rows=m.records_from_commit(c,s,0,0)
        with self.assertRaisesRegex(ValueError,'remain .5'):
            m.metrics(rows,[dict(Q[0],pmin=.4)])
        c['episodes'][0]['contact_cost']=float('nan')
        with self.assertRaisesRegex(ValueError,'Invalid resource'):m.records_from_commit(c,s,0,0)

    def test10_default_inspection_never_reads_outcomes(self):
        from unittest import mock
        with mock.patch.object(m,'read',side_effect=AssertionError('Outcome read forbidden')):
            status=m.inspect(m.ROOT)
        self.assertIn(status['status'],('WAIT_COMPLETE_CAL_NEWVAL_NATIVE','FILES_PRESENT_NOT_YET_ANALYZED'))
        self.assertFalse(status['outcomes_read'])

    def test11_native_marginal_model_retains_prefix_and_failure_mass_cost(self):
        prefixes=[dict(reach=1,prefix_t=2,prefix_c=3),dict(reach=0,prefix_t=4,prefix_c=6)]
        native=[dict(success=1,close_t=3,close_c=5),dict(success=0,close_t=7,close_c=9)]
        q=[dict(query_id='q',duration_budget=5,contact_budget=8,pmin=.5)]
        v=m.native_marginal_proxy(prefixes,native,q)
        self.assertEqual(v['joint']['q'],.25)
        self.assertEqual(v['all_path_mean_t'],5.5)
        self.assertEqual(v['all_path_mean_c'],8)

    def test12_chain_exchange_keeps_failure_denominators_cost_and_actual_j_reference(self):
        prefixes={cid:[dict(reach=1,prefix_t=2,prefix_c=3),dict(reach=0,prefix_t=4,prefix_c=6)]
                  for cid in ('a','b','c','d')}
        banks={cid:[dict(reach=1,success=1,close_t=3,close_c=5),
                    dict(reach=1,success=0,close_t=7,close_c=9),
                    dict(reach=0,success=0,close_t=0,close_c=0)]for cid in prefixes}
        q=[dict(query_id='q',duration_budget=5,contact_budget=8,pmin=.5)]
        actual={cid:{'q':i/10}for i,cid in enumerate(prefixes)}
        v=m.chain_exchange_matrix(prefixes,banks,q,actual)
        self.assertEqual((v['shape'],len(v['rows'])),([4,4],16))
        row=next(r for r in v['rows']if r['prefix_empirical_group']=='a'and r['downstream_TRAIN_group']=='b')
        self.assertEqual(row['reference_actual_system'],'b')
        self.assertEqual(row['reference_actual_joint'],actual['b'])
        self.assertEqual(row['downstream_entry_n'],2)
        self.assertEqual(row['prediction']['joint']['q'],.25)
        self.assertEqual(row['prediction']['all_path_mean_t'],5.5)
        self.assertEqual(row['prediction']['all_path_mean_c'],8)
        self.assertAlmostEqual(row['prediction_minus_actual_j']['q'],.25-.1)

    def test13_chain_exchange_missing_bank_is_not_zero_prediction(self):
        c,s=fixture();rows=m.records_from_commit(c,s,0,0)
        groups={cid:copy.deepcopy(rows)for cid in ('a','b','c','d')}
        banks=copy.deepcopy(groups);banks['b']=[r for r in banks['b']if not r['reach']]
        actual={cid:{'fixed':0.}for cid in groups}
        v=m.chain_exchange_matrix(groups,banks,Q,actual)
        missing=[r for r in v['rows']if r['downstream_TRAIN_group']=='b']
        self.assertEqual(len(missing),4)
        self.assertTrue(all(r['status']=='MISSING_TRAIN_CLOSE_ENTRIES'and r['prediction']is None
                            and r['prediction_minus_actual_j']is None for r in missing))

if __name__=='__main__':unittest.main()
