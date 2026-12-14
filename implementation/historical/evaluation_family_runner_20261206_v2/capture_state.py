"""Read-only initial-state telemetry. Imports torch only inside actual capture."""
from pathlib import Path
import hashlib
import json
import math


def compare_values(current,reference,rtol=1e-5,atol=5e-5):
    rows=[]
    def walk(a,b,path):
        if hasattr(a,'detach') or hasattr(b,'detach'):
            import torch
            if not(hasattr(a,'detach') and hasattr(b,'detach')) or a.shape!=b.shape:
                rows.append({'path':path,'kind':'tensor_shape','matched':False});return
            x,y=a.detach().cpu().double(),b.detach().cpu().double()
            finite=torch.isfinite(x)&torch.isfinite(y);close=finite&(torch.abs(x-y)<=atol+rtol*torch.abs(y))
            rows.append({'path':path,'kind':'tensor','matched':bool(close.all()),'numel':x.numel(),
                'absolute_difference':float(torch.abs(x-y)[finite].max()) if bool(finite.any()) else None,
                'failure_count':int((~close).sum())});return
        if isinstance(a,dict) and isinstance(b,dict):
            if set(a)!=set(b):rows.append({'path':path,'kind':'keys','matched':False});return
            for key in sorted(a):walk(a[key],b[key],path+'/'+str(key))
        elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
            if len(a)!=len(b):rows.append({'path':path,'kind':'shape','matched':False});return
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,path+'/'+str(i))
        elif isinstance(a,(float,int)) and isinstance(b,(float,int)):
            good=math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*abs(b)
            rows.append({'path':path,'kind':'number','matched':good,'absolute_difference':abs(a-b) if math.isfinite(a) and math.isfinite(b) else None})
        else:rows.append({'path':path,'kind':'non_numeric','matched':a==b})
    walk(current,reference,'')
    return {'allclose':bool(rows) and all(x['matched'] for x in rows),'numeric_leaf_count':sum(x.get('numel',1) for x in rows if x['kind'] in ('number','tensor')),
        'max_abs':max((x.get('absolute_difference') or 0 for x in rows),default=0),
        'failure_count':sum(x.get('failure_count',int(not x['matched'])) for x in rows),'first_failures':[x for x in rows if not x['matched']][:16]}


class BoundedSnapshotWriter:
    """Stream cap checked before every serialized byte write."""
    def __init__(self,stream,remaining):
        if remaining<=0:raise ValueError('No bounded snapshot bytes remain')
        self.stream,self.remaining=stream,remaining
    def write(self,data):
        if memoryview(data).nbytes>self.remaining:raise ValueError('Bounded snapshot serialization bytes exceeded')
        n=self.stream.write(data);self.remaining-=n;return n
    def flush(self):return self.stream.flush()
    def tell(self):return self.stream.tell()


def capture(frame,folder,label,atomic,sha,diagnostic,snapshot_cap):
    import torch
    loc=frame.f_locals;u=loc['u'];env=loc['env'];obs=loc['obs'];n=int(loc['n'])
    def cpu(v):
        if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
        if hasattr(v,'raw_pose'):return cpu(v.raw_pose)
        if isinstance(v,dict):return {str(k):cpu(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [cpu(x) for x in v]
        if v is None or isinstance(v,(str,int,float,bool)):return v
        raise TypeError('Unsupported actual capture value: '+type(v).__name__)
    robot=u.agent.robot
    parts={'robot_qpos':cpu(robot.qpos),'robot_qvel':cpu(robot.qvel),'robot_root_pose':cpu(robot.pose.raw_pose),
        'tcp_pose':cpu(u.agent.tcp.pose.raw_pose),'robot_root_linear_velocity':cpu(robot.get_root_linear_velocity()),
        'robot_root_angular_velocity':cpu(robot.get_root_angular_velocity()),'robot_qf':cpu(robot.qf)}
    for i,obj in enumerate(u.subtask_objs):
        if obj is not None:parts.update({f'object{i}_pose':cpu(obj.pose.raw_pose),f'object{i}_linear_velocity':cpu(obj.linear_velocity),f'object{i}_angular_velocity':cpu(obj.angular_velocity)})
    for i,art in enumerate(u.subtask_articulations):
        if art is not None:parts.update({f'articulation{i}_qpos':cpu(art.qpos),f'articulation{i}_qvel':cpu(art.qvel),f'articulation{i}_pose':cpu(art.pose.raw_pose)})
    for key,value in parts.items():
        if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite basic physical component: '+key)
    spawn=cpu(u.spawn_selection_idxs) if hasattr(u,'spawn_selection_idxs') else None
    if loc['spec']['mode']=='standalone' and spawn is None:raise ValueError('Native premade spawn selection indices unavailable')
    folder=Path(folder);folder.mkdir(exist_ok=True);path=folder/(label+'.pt')
    basic={'label':label,'lane_count':n,'components':{k:v.tolist() for k,v in parts.items()},'spawn_indices':spawn,
        'spawn_indices_status':'actual_native_indices' if spawn is not None else 'not_exposed_by_native_chain_env',
        'build_config_idxs':list(u.build_config_idxs),'task_plan_idxs':u.task_plan_idxs.detach().cpu().tolist()}
    # JSON basic physics is committed BEFORE optional/full auxiliary APIs are read.
    if isinstance(basic['spawn_indices'],torch.Tensor):basic['spawn_indices']=basic['spawn_indices'].tolist()
    atomic(path.with_suffix('.basic.json'),basic)
    try:
        def controller_state(controller):
            result={'class':type(controller).__name__,'get_state':cpu(controller.get_state())}
            for name in ('_start_qpos','_target_qpos','_step','_step_size'):
                if hasattr(controller,name):result[name]=cpu(getattr(controller,name))
            if hasattr(controller,'controllers'):result['children']={k:controller_state(v) for k,v in controller.controllers.items()}
            return result
        history={};wrapper=env
        for _ in range(12):
            if '_frames' in vars(wrapper):history[type(wrapper).__name__]=cpu({k:list(v) for k,v in vars(wrapper)['_frames'].items()})
            wrapper=vars(wrapper).get('env',vars(wrapper).get('_env'))
            if wrapper is None:break
        full={'label':label,'components':parts,'full_sim_state':cpu(u.get_state_dict()),
            'agent_state':cpu(diagnostic.read_agent_state(u.agent)),'controller':controller_state(u.agent.controller),
            'drive_targets':{'target_qpos':cpu(robot.px.cuda_articulation_target_qpos.torch()[robot._data_index,:robot.max_dof]),
                             'target_qvel':cpu(robot.px.cuda_articulation_target_qvel.torch()[robot._data_index,:robot.max_dof])},
            'frame_history':history,'wrapped_observation':cpu(obs),'spawn_selection_idxs':spawn}
        temp=path.with_suffix('.tmp')
        remaining=snapshot_cap-sum(p.stat().st_size for p in folder.glob('*'))
        with temp.open('wb') as stream:torch.save(full,BoundedSnapshotWriter(stream,remaining))
        if sum(p.stat().st_size for p in folder.glob('*'))>snapshot_cap:raise ValueError('Bounded snapshot bytes exceeded')
        temp.replace(path);atomic(path.with_suffix('.receipt.json'),{'full_snapshot_sha256':sha(path),'full_snapshot':str(path),'basic_snapshot':str(path.with_suffix('.basic.json'))})
    except BaseException as error:
        atomic(path.with_suffix('.capture_error.json'),{'error':repr(error),'basic_snapshot_committed':True,'not_missing_or_silently_omitted':True});raise
    return basic,full
