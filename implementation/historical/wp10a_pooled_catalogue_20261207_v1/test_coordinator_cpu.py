import importlib.util
from pathlib import Path
import tempfile
import unittest
import json

P=Path(__file__).with_name('coordinator.py')
s=importlib.util.spec_from_file_location('wp10a_coordinator_test',P)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class CoordinatorCPU(unittest.TestCase):
    def test_01_original_policies_and_anonymous_pool(self):
        policies,maps=m.catalogue()
        self.assertEqual(len(policies),14)
        self.assertEqual(maps['open']['O1'],'open_original')
        self.assertEqual(maps['pick']['P7'],'pick_gentle_s7001')
        self.assertEqual(len(set(maps['open'].values())),7)
    def test_02_mixed_pair_native_choices(self):
        _,maps=m.catalogue();c=m.pair(maps,'O2/P6')
        self.assertEqual(c['choices'],{'open':'open_control_s7000','pick':'pick_fast_s7001'})
        self.assertEqual(c['combination_id'],'open_control_s7000|pick_fast_s7001')
    def test_03_no_frozen_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'f.json';m.freeze(p,{'a':1});m.freeze(p,{'a':1})
            with self.assertRaises(AssertionError):m.freeze(p,{'a':2})
            self.assertEqual(json.loads(p.read_text()),{'a':1})
    def test_04_clean_missing_is_null(self):
        import numpy as np
        self.assertEqual(m.clean({'x':np.array([np.nan,1]),'b':np.bool_(False)}),{'x':[None,1.0],'b':False})
    def test_05_plan_precedes_current_source(self):
        self.assertEqual(m.sha(m.OUT/'PLAN.json'),m.PLAN_SHA)
        self.assertEqual(m.read(m.OUT/'PLAN.json')['training'],0)
    def test_06_source_enforces_actual_closure_and_caps(self):
        text=P.read_text()
        for token in ["closure['complete']",'raw_physics_lane_steps_reserved','source_sha256','No blind restart','original_UUID_locks_unchanged','all(x[\'state\']==\'completed\'','not np.isfinite(arr']:
            self.assertIn(token,text)
        self.assertNotIn('reserve_eval_task(',text)
        self.assertNotIn('write_eval(',text)

if __name__=='__main__':unittest.main()
