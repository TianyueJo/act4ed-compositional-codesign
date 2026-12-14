from pathlib import Path
from datetime import datetime, timezone
import subprocess,json,concurrent.futures

R=Path('/data/tianyuez/category_theory/mshab_research_20261206')
O=R/'outputs/next_plan_20261207_v1'
CODE=r'''
from pathlib import Path
from datetime import datetime,timezone
import subprocess,json,os
host=HOST;root=Path(ROOT)
def proc(pid):
 try:
  p=Path('/proc',str(pid));s=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(pid=pid,ticks=s[19],state=s[0],uid=p.stat().st_uid,argv=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(),cgroup=(p/'cgroup').read_text())
 except FileNotFoundError:return None
units=[];before=[]
for seed in (7000,7001,7002):
 for g in range(4):
  unit=f'crl-mshab-ev6_full_s{seed}_calibration-{host}-g{g}.service'
  cp=subprocess.run(['systemctl','--user','show',unit,'--property=MainPID','--value'],capture_output=True,text=True,timeout=12)
  pid=int(cp.stdout.strip() or '0')
  if not pid:continue
  p=proc(pid);assert p and p['uid']==os.getuid() and unit in p['cgroup'],p
  phase=f'ev6_full_s{seed}_calibration'
  assert phase in p['argv'] and 'fair-worker' in p['argv'],p
  descendants=[];pending=[pid]
  while pending:
   parent=pending.pop()
   try:children=[int(v) for v in Path('/proc',str(parent),'task',str(parent),'children').read_text().split()]
   except FileNotFoundError:children=[]
   for child in children:
    q=proc(child)
    if q:
     assert q['uid']==os.getuid() and unit in q['cgroup'],q
     descendants.append(q);pending.append(child)
  before.append(dict(unit=unit,parent=p,descendants=descendants));units.append(unit)
out=root/'outputs/next_plan_20261207_v1';out.mkdir(parents=True,exist_ok=True)
(out/f'FULL_CANCEL_BEFORE_{host}.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),host=host,units=before),ensure_ascii=False,indent=2)+'\n')
argv=['systemctl','--user','stop',*units]
cp=subprocess.run(argv,capture_output=True,text=True,timeout=115) if units else None
after=[]
for row in before:
 after.append(dict(unit=row['unit'],old_parent=proc(row['parent']['pid']),old_descendants=[proc(p['pid']) for p in row['descendants']]))
result=dict(utc=datetime.now(timezone.utc).isoformat(),host=host,argv=argv,returncode=cp.returncode if cp else 0,stdout=cp.stdout if cp else '',stderr=cp.stderr if cp else '',after=after,
 reason='Explicit new user plan cancels full256x3; current cases may be partial, all physical cost/uncertain reservations preserved; not a lossless drain',quick_aux_training_untouched=True,source_spec_queue_unchanged=True)
(out/f'ACTUAL_FULL_CANCEL_{host}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False));assert result['returncode']==0
'''
def run(host):
 root=str(R) if host=='w1' else '/data/tianyue/category_theory/mshab_research_20261206'
 code=CODE.replace('HOST',repr(host)).replace('ROOT',repr(root));compile(code,'cancel_'+host,'exec')
 argv=['python3','-'] if host=='w1' else ['ssh','-p','8008','-oBatchMode=yes','-oConnectTimeout=12','tianyue@10.45.6.114','python3 -']
 p=subprocess.run(argv,input=code,text=True,capture_output=True,timeout=135)
 receipt=dict(utc=datetime.now(timezone.utc).isoformat(),host=host,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
 with (O/f'ROOT_CANCEL_RECEIPT_{host}.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
 print(json.dumps(receipt,ensure_ascii=False),flush=True);return p.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 rc=list(pool.map(run,['w1','w2']))
assert rc==[0,0],rc
