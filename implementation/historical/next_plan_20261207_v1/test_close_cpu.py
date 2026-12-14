from pathlib import Path
import importlib.util, unittest, tempfile, copy
P=Path(__file__).with_name('close_center.py')
sp=importlib.util.spec_from_file_location('close_cpu',P);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)

class E:
    def __init__(self,t,c,s=True):self.duration=t;self.contact=c;self.success=s
def quantile(a,q):
    a=sorted(a);i=(len(a)-1)*q;j=int(i);return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)

class CPU(unittest.TestCase):
    def test_subset_only_four_close(self):
        import itertools
        mids=['open','pick','place','close'];modules=[];pol={}
        for mid in mids:
            ids=[mid+'_original']+[mid+'_'+v+'_s7000' for v in ['control','fast','gentle']]
            modules.append({'module_id':mid,'candidates':[{'candidate_id':c} for c in ids]})
            pol.update({c:{'checkpoint':c,'config':c} for c in ids})
        pol['navigate_original']={}
        phys=[]
        for row in itertools.product(*(a['candidates'] for a in modules)):
            ids=[a['candidate_id'] for a in row];choices=dict(zip(mids,ids));choices['navigate']='navigate_original'
            phys.append({'combination_id':'|'.join(ids),'choices':choices})
        cat={'modules':modules,'combinations':[dict(c,choices={k:v for k,v in c['choices'].items() if k!='navigate'}) for c in phys]}
        before=copy.deepcopy(cat)
        out,kept,p=m.subset(cat,phys,pol)
        self.assertEqual(cat,before);self.assertEqual(len(kept),4);self.assertEqual(len(p),8)
        self.assertEqual([len(a['candidates']) for a in out['modules']],[1,1,1,4])
    def test_query_only_original_success(self):
        q=m.query_grid([E(100,400),E(200,800),E(1,1,False)],quantile)
        self.assertEqual(len(q['queries']),6);self.assertEqual(q['queries'][0]['duration_budget'],150)
        self.assertEqual(q['queries'][-1]['duration_budget'],5000);self.assertEqual(q['queries'][0]['contact_budget'],500)
        self.assertTrue(all(a['pmin']==.5 for a in q['queries']))
    def test_no_success_predeclared_fallback(self):
        q=m.query_grid([E(1,1,False)],quantile)
        self.assertIn('fallback',q['provenance']);self.assertEqual(q['queries'][0]['duration_budget'],3000)
    def test_metadata_order_reward_independent_and_unique(self):
        rows=[{'build_config_name':str(i%3),'init_config_name':str(i)} for i in range(20)]
        a=m.balanced_order(rows,'fixed');b=m.balanced_order(list(reversed(rows)),'fixed')
        self.assertEqual(a,b);self.assertEqual(len({p['init_config_name'] for p in a}),20)
        self.assertEqual(len({p['build_config_name'] for p in a[:3]}),3)
    def test_final_source_panels_and_caps(self):
        panels={'new_panels':{'close_center':[{'path':f'/p/{i}.json'} for i in range(4)]}}
        cal=m.specs_for('calibration',{},[],{},panels);val=m.specs_for('test',{},[],{},panels)
        self.assertEqual(sum(a[2]['transition_cap'] for a in cal),1280000)
        self.assertEqual([a[3] for a in cal],['w2','w1','w2','w1'])
        self.assertEqual([a[2]['seed'] for a in cal],list(range(188000,188004)))
        self.assertEqual([a[2]['seed'] for a in val],list(range(288000,288004)))
        self.assertEqual([a[2]['task_plan_fp'] for a in val],[f'/p/{i}.json' for i in range(4)])
    def test_freeze_refuses_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';m.freeze(p,{'a':1});m.freeze(p,{'a':1})
            with self.assertRaises(AssertionError):m.freeze(p,{'a':2})

if __name__=='__main__':unittest.main()
