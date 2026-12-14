"""Synthetic metadata only: no prepare, simulator, inference, service or VAL read."""
from contextlib import contextmanager
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from unittest import mock

P=Path(__file__).with_name('local_supplement.py')
sp=importlib.util.spec_from_file_location('supplement_cpu',P)
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,sort_keys=True)+'\n')

class CPU(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.q=self.root/'outputs/wp2_feasibility_surface_20261207_v1/seed7000/FROZEN_NEW_QUERIES.json'
        self.cat=self.root/'outputs/evaluation_ev6/localquick_v1/catalogues/local_s7000.json'
        self.forecast=self.root/'outputs/wp5_forecast_freeze_20261207_v1/seed7000/FROZEN_PREDICTIONS.json'
        self.source=self.root/m.FORECAST_SOURCE;self.source.parent.mkdir(parents=True)
        self.source.write_text('# synthetic fixture, never executed\n')
        queries=[{'id':f'Q{i}','D':100+i,'C':1000+i,'p_min':.5 if i%2 else .75} for i in range(18)]
        put(self.q,{'status':'FROZEN_TRAIN_ONLY_FUTURE_INDEPENDENT_VAL_REQUIRED',
                    'old_queries_and_VAL_unchanged':True,'queries':queries})
        combos=[{'combination_id':f'o{i}|p{j}','choices':{'open':f'o{i}','pick':f'p{j}'}} for i in range(4) for j in range(4)]
        put(self.cat,{'combinations':combos})
        self.plan=self.root/m.FORECAST_PLAN
        put(self.plan,{'source_and_query_pins':{str(self.q.relative_to(self.root)):digest(self.q),
                                              m.FORECAST_SOURCE:digest(self.source)}})
        self.source_sha=digest(self.source);self.plan_sha=digest(self.plan)
        qs=[dict(query_id=q['id'],D=q['D'],C=q['C'],p_min=q['p_min']) for q in queries]
        rows=[{'combination_id':c['combination_id'],'model_label':f'M{i}',
               'open_candidate_id':c['choices']['open'],'pick_candidate_id':c['choices']['pick'],
               'prediction':{'model':name,'probabilities':{q['query_id']:.5 for q in qs}},
               'target_own_chain_prefix_used':False,'reference_outcomes_scored':False}
              for c in combos for i,name in enumerate(m.FORECAST_MODELS)]
        self.value={'protocol':'wp2-newquery-prediction-freeze-v1',
                    'status':'FROZEN_BEFORE_NEW_INDEPENDENT_VAL','study_seed':7000,
                    'source_sha256':self.source_sha,'plan_sha256':self.plan_sha,
                    'query_source_path':str(self.q),'query_source_sha256':digest(self.q),
                    'queries':qs,'models':list(m.FORECAST_MODELS),'predictions':rows,
                    'coverage':{f'M{i}':16 for i in range(4)},
                    'training_provenance':{'catalogue_sha256':digest(self.cat)},
                    'old_VAL_read':False,'new_VAL_read':False,
                    'new_environment_interactions':0,'new_policy_inference':0,'new_updates':0}
        put(self.forecast,self.value)

    @contextmanager
    def pins(self):
        with mock.patch.object(m,'FORECAST_SOURCE_SHA',self.source_sha),mock.patch.object(m,'FORECAST_PLAN_SHA',self.plan_sha):
            yield

    def check(self,value=None):
        if value is not None:put(self.forecast,value)
        with self.pins():return m.validate_forecast(self.root,7000,self.q,self.cat)

    def bad(self,change):
        value=copy.deepcopy(self.value);change(value)
        with self.assertRaises((ValueError,FileNotFoundError,KeyError)):self.check(value)

    def test01_valid_exact_metadata(self):
        a=self.check()
        self.assertEqual((a['study_seed'],a['queries'],a['combinations'],a['prediction_rows']),(7000,18,16,64))
        self.assertEqual(a['forecast_sha256'],digest(self.forecast))

    def test02_wrong_seed_refused(self):
        self.bad(lambda f:f.update(study_seed=7001))

    def test03_query_hash_and_exact_query_identity(self):
        for change in (lambda f:f.update(query_source_sha256='0'*64),
                       lambda f:f['queries'][0].update(query_id='other'),
                       lambda f:f['queries'][0].update(D=10101),
                       lambda f:f['queries'][0].update(p_min=.9)):
            with self.subTest(change=change):self.bad(change)

    def test04_source_plan_and_status_pins(self):
        for change in (lambda f:f.update(source_sha256='0'*64),
                       lambda f:f.update(plan_sha256='0'*64),
                       lambda f:f.update(status='DRAFT'),
                       lambda f:f.update(protocol='old-protocol')):
            with self.subTest(change=change):self.bad(change)

    def test05_exact_16_by_4_no_duplicates_or_missing(self):
        self.bad(lambda f:f['predictions'].pop())
        self.bad(lambda f:f['predictions'].__setitem__(1,copy.deepcopy(f['predictions'][0])))
        self.bad(lambda f:f['predictions'][0].update(combination_id='unknown'))

    def test06_row_model_and_candidate_identity(self):
        self.bad(lambda f:f['predictions'][0]['prediction'].update(model=m.FORECAST_MODELS[1]))
        self.bad(lambda f:f['predictions'][0].update(model_label='M4'))
        self.bad(lambda f:f['predictions'][0].update(open_candidate_id='other'))
        self.bad(lambda f:f.update(models=list(reversed(m.FORECAST_MODELS))))

    def test07_null_abstention_is_preserved_not_quality_gate(self):
        f=copy.deepcopy(self.value)
        f['predictions'][0]['prediction']['probabilities']=None
        f['coverage']['M0']=15
        a=self.check(f)
        self.assertEqual(a['coverage']['M0'],15)

    def test08_invalid_probabilities_and_coverage_refused(self):
        self.bad(lambda f:f['predictions'][0]['prediction']['probabilities'].pop('Q0'))
        self.bad(lambda f:f['predictions'][0]['prediction']['probabilities'].update(Q0=float('nan')))
        self.bad(lambda f:f['predictions'][0]['prediction']['probabilities'].update(Q0=1.1))
        self.bad(lambda f:f['coverage'].update(M0=15))

    def test09_scope_and_catalogue_refused(self):
        self.bad(lambda f:f.update(new_VAL_read=True))
        self.bad(lambda f:f.update(new_policy_inference=1))
        self.bad(lambda f:f['training_provenance'].update(catalogue_sha256='0'*64))
        self.bad(lambda f:f['predictions'][0].update(target_own_chain_prefix_used=True))

    def test10_dependency_tamper_and_missing_forecast_refused(self):
        self.source.write_text('tampered\n')
        with self.assertRaisesRegex(ValueError,'source bytes'):self.check()
        self.source.write_text('# synthetic fixture, never executed\n')
        self.forecast.unlink()
        with self.assertRaisesRegex(ValueError,'before any new VAL'):self.check()

    def test11_rejection_precedes_deps_files_and_task_writes(self):
        f=copy.deepcopy(self.value);f['study_seed']=7001;put(self.forecast,f)
        output=self.root/'outputs/uncreated_supplement'
        with self.pins(),mock.patch.object(m,'R',self.root),mock.patch.object(m,'OUT',output),\
             mock.patch.object(m.cc,'deps') as deps,mock.patch.object(m.cc,'freeze') as freeze:
            with self.assertRaisesRegex(ValueError,'wrong seed'):m.plan_prepare(7000)
            deps.assert_not_called();freeze.assert_not_called()
        self.assertFalse(output.exists())

    def test12_production_pins_match_actual_source_bytes(self):
        self.assertEqual(digest(m.R/m.FORECAST_SOURCE),m.FORECAST_SOURCE_SHA)
        self.assertEqual(digest(m.R/m.FORECAST_PLAN),m.FORECAST_PLAN_SHA)

if __name__=='__main__':unittest.main()
