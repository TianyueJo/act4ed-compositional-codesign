import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sp=importlib.util.spec_from_file_location('wp9_data_test',Path(__file__).with_name('data_adapter.py'))
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)


def records():
    out=[]
    for i in range(4):
        for j in range(4):
            for lane in range(16):
                ok=lane%2==0;cid=f'private{i}{j}'
                out.append(m._anon_local(dict(pair=[i,j],cid=cid,sample_id=f'{cid}/88000:{lane}:0:0',
                    lane=lane,repeat=0,block={'build':'scene'+str(lane),'init':'init'+str(lane)},
                    open_ok=ok,ta=3.,ca=5.,h=[1.,0.,3.,4.,0.,0.,0.,1.] if ok else None,
                    downstream=[int(lane%4==0),2.,7.] if ok else None,
                    success=int(ok and lane%4==0),total_t=5. if ok else 3.,total_c=12. if ok else 5.)))
    return out


class Tests(unittest.TestCase):
    def test_1_exact_anonymous_join_failure_mass(self):
        r=records();a=m.audit_local(r);self.assertEqual(a['episodes'],256)
        self.assertEqual(a['Pick_samples'],128);self.assertEqual(a['open_failures'],128)
        self.assertEqual(r[0]['tcp_object_distance'],5.)
        self.assertTrue(all('private' not in x['sample_id'] and 'private' not in x['cid'] for x in r))
        n=m.numpy_rows(r);self.assertTrue(np.isnan(n['opening'][1]));self.assertFalse(n['pick_present'][1])
        self.assertEqual(n['C'][1],5.)

    def test_2_missing_handoff_and_wrong_resource_stop(self):
        r=records();r[0]['handoff_present']=False
        with self.assertRaises(ValueError):m.audit_local(r)
        r=records();r[1]['total_t']=4
        with self.assertRaises(ValueError):m.audit_local(r)
        r=records();r[1]['total_c']=7
        with self.assertRaises(ValueError):m.audit_local(r)

    def test_3_duplicate_panel_and_missing_feature_stop(self):
        r=records();r[0]['sample_id']=r[1]['sample_id']
        with self.assertRaises(ValueError):m.audit_local(r)
        raw=dict(pair=[0,0],cid='x',sample_id='x/e',open_ok=True,h=None,downstream=[1,1,1])
        with self.assertRaises(ValueError):m._anon_local(raw)

    def test_4_native64_preserves_failures_and_pairing(self):
        rows=[dict(cid='private',sample_id='private/'+str(i),lane=i%16,repeat=i//16,success=0,total_t=9.,total_c=3.,block={}) for i in range(64)]
        out=m._native_rows({'private':rows},{'private':'O1'})
        self.assertEqual(len(out['O1']),64);self.assertEqual(sum(r['total_c'] for r in out['O1']),192.)
        self.assertTrue(all(r['sample_id'].startswith('O1/') for r in out['O1']))
        with self.assertRaises(ValueError):m._native_rows({'private':rows[:-1]},{'private':'O1'})

    def test_5_fourfold_exclusion_reuses_frozen_rule(self):
        r=records();held_all=set()
        for f in range(4):
            fit,held=m.split_fold(r,f)
            self.assertEqual(len(fit),192);self.assertEqual(len(held),64)
            self.assertFalse({x['sample_id'] for x in fit}&{x['sample_id'] for x in held})
            held_all.update(tuple(x['pair']) for x in held)
        self.assertEqual(len(held_all),16)

    def test_6_gate_before_any_val_loader_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);out=root/m.OUT_REL;out.mkdir(parents=True)
            work=root/'work/wp9_component_solver_20261207_v1';work.mkdir(parents=True)
            plan={'protocol':'wp9-component-codesign-offline-v1'}
            for p in [work/'PLAN.json',out/'PLAN.json']:p.write_text(json.dumps(plan))
            digest=m.sha(work/'PLAN.json');m.bind_plan(digest,root)
            cp=out/'FROZEN_CHOICES.json';cp.write_text(json.dumps({'plan_sha256':digest,'E4':[]}))
            mp=out/'MANIFEST_PRE_VAL.json';mp.write_text(json.dumps({'files':{'FROZEN_CHOICES.json':m.sha(cp)}}))
            receipt=dict(choices_path=str(cp),choices_sha256=m.sha(cp),manifest_path=str(mp),manifest_sha256=m.sha(mp))
            self.assertEqual(m.verify_freeze_receipt(receipt,root)['E4'],[])
            cp.write_text('{}')
            with patch.object(m,'_module',side_effect=AssertionError('VAL loader must not be reached')):
                with self.assertRaises(ValueError):m.load_val(7000,receipt,root)
                with self.assertRaises(ValueError):m.load_close_val(7000,receipt,root)

    def test_7_close_recorded_opening_and_zero_action(self):
        r=dict(cid='open_original|pick_original|place_original|close_original',episode_id='e',batch=0,lane=0,
               success=0,reach=1,total_t=3.,total_c=7.,prefix_t=3.,prefix_c=7.,close_t=0.,close_c=0.,
               scene='s',init='i',entry_features={'recorded_opening_fraction':.7})
        row=m._anon_close([r])[0];self.assertEqual(row['cid'],'C1');self.assertEqual(row['entry_opening_fraction'],.7)
        self.assertTrue(m.numpy_rows([row],'close')['reach'][0]);self.assertEqual(row['close_t'],0)

    def test_8_real_loader_requires_external_plan_bind(self):
        with tempfile.TemporaryDirectory() as t:
            with patch.object(m,'_module',side_effect=AssertionError('No source/data loader before PLAN gate')):
                with self.assertRaises(ValueError):m.load_train(7000,Path(t))


if __name__=='__main__':unittest.main()
