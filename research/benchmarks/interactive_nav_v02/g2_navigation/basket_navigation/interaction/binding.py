"""Useful only for sealed simulation trials. Never consumes reference poses."""
from pathlib import Path
import math, os, shutil, sys
import numpy as np
from relay import R, C, B, ROOT, MODEL, setup, loadtask, seed, read, sha, emit, head
from resume import verify, resume
from bk_staged import line, valid
A=ROOT/'agents/vision'
MULTI=A/'multi'
RUNS=A/'runs'
def check_bundle(bundle,rt,index=0):
    setup()
    assert __debug__
    plan,meta=verify(bundle,index)
    tid=meta['task']
    assert not meta['physical_execution_authorized']
    source=loadtask(tid,meta['source'])
    assert source['task']==meta['original_request']
    task=read(rt/'task.json')
    assert all(task[k]==v for k,v in source['task'].items())
    stages=meta['stages']
    keys=[x['key'] for x in source['stages']]
    assert 1<=len(keys)<=3 and len(keys)==len(set(keys))
    assert [x['key'] for x in stages]==keys[index:]
    assert [x['index'] for x in stages]==list(range(index,len(keys)))
    if index==0:
        assert bundle.parent.parent==MULTI and bundle.name==tid
        selector=Path(__file__).parent/'relay.py'
        assert np.allclose(plan['start'],task['start_position_m'][:2])
        assert abs(head(math.degrees(plan['yaw_rad']-task['start_yaw_rad'])))<.01
    else:
        selector=Path(__file__).parent/'relay.py'
        records=read(bundle/'completed.json')
        assert len(records)==index
        assert [x['key'] for x in records]==keys[:index]
        assert np.allclose(records[-1]['base_xy'],plan['start'])
        assert abs(head(math.degrees(records[-1]['base_yaw_rad']-plan['yaw_rad'])))<.01
    last=None
    for h in stages:
        k=h['index']
        p,_=verify(bundle,k)
        assert p['task']==tid and p['scene']==tid[:3] and p['asset']=='basket_woven'
        assert p['code']==sha(ROOT/'scripts/bk_staged.py') and p['selector']==sha(selector)
        assert p['release']==C and p['decision']==source['decision'] and p['estimate']==source['obs_sha']
        tr=source['obs']['tracks'][h['key']]
        assert p['spread_mm']<=20. and tr['status']!='rescan'
        assert np.allclose(p['expected_xy'],tr['xy']) and abs(head(p['object_yaw_deg']-tr['yaw']))<.01
        assert p['seed_name']==h['family'] and p['orientation']==('opposite_hypothesis' if h['inverse'] else 'primary')
        sd=seed(h['family'],h['inverse'])
        assert (ROOT/h['motion']).resolve()==(sd['seed']/'motion.json').resolve()
        assert (ROOT/h['fk']).resolve()==sd['fk'].resolve()
        info=read(sd['seed']/'summary.json')
        assert info['origin']==sha(B/'basket_test/grasp_seed.json') and info['standby']==sha(rt/'pose.json')
        assert sd['hash']==h['motion_sha']==p['motion']
        assert abs(head(p['base_yaw_deg']-tr['yaw']+sd['skill']['object_yaw_deg']-180*int(h['inverse'])))<.01
        assert np.allclose(h['start'],p['start']) and np.allclose(h['goal'],p['goal'])
        if last is not None:
            assert np.allclose(p['start'],last['goal'])
            assert abs(head(math.degrees(p['yaw_rad'])-last.get('exit_heading_deg',last['base_yaw_deg'])))<.01
        with np.load(bundle/('stage%d'%k)/'layers.npz') as d:
            pts=p['carry_path']['waypoints'] if 'carry_path' in p else [p['pick'],p['drop']]
            assert np.allclose(pts[0],p['pick']) and np.allclose(pts[-1],p['drop'])
            assert all(valid(d['carry'],line(d['origin'],a,np.subtract(b,a))) for a,b in zip(pts,pts[1:]))
        last=p
    assert np.allclose(last['goal'],task['goal_position_m'][:2])
    return plan,meta

def source_dir(run,i):
    return MULTI/read(run/'manifest.json')['plan'] if not i else run/('update%d'%i)

def bind(run,rt,i):
    bundle=source_dir(run,i)
    p,meta=check_bundle(bundle,rt,i)
    h=meta['stages'][0]
    dest=run/('step%d'%i);dest.mkdir()
    src=bundle/('stage%d'%i)
    files={'plan.json':src/'plan.json','layers.npz':src/'layers.npz','motion.json':ROOT/h['motion']}
    for key,v in files.items():
        shutil.copyfile(v,dest/key)
        assert sha(dest/key)==sha(v)
    record=dict(index=i,key=p['key'],source=str(bundle.relative_to(A)),summary=sha(bundle/'summary.json'),
                plan=h['plan_sha'],motion=h['motion_sha'],grid=p['grid'],fk=h['fk_sha'])
    if i:record.update(completed=sha(bundle/'completed.json'))
    emit(dest/'bound.json',record)
    return dest

def advance(run,rt,i,xy,yaw):
    """Use post-release depth and odometry only, no Isaac object states."""
    bundle=source_dir(run,i);dest=run/('update%d'%(i+1))
    measured=read(run/('step%d'%i)/'post_scan.json')
    assert measured['accepted'] and 'synthetic' not in str(measured.get('source','')).lower()
    manifest=read(run/'manifest.json')
    ans=resume(bundle,i,measured,list(map(float,xy[:2])),float(yaw),dest)
    final=i+1==len(manifest['keys'])
    assert ans['status']==('connected' if final else 'replanned')
    assert ans['observations']==i+1 and ans['task']==manifest['task']
    if not final:bind(run,rt,i+1)
    emit(run/('step%d'%i)/'handoff.json',dict(result=ans,step_index=i,xy=list(xy[:2]),yaw_rad=float(yaw)))
    return ans

def prepare(run,rt,bundle):
    assert run.parent==RUNS and not run.exists() and run.name.startswith('bkexp_')
    assert rt.parent==R and rt.name.startswith('bkrt_')
    p,meta=check_bundle(bundle,rt)
    assert p['task']==os.environ['G2_TASK_ID']
    run.mkdir(parents=True)
    manifest=dict(task=p['task'],plan=str(bundle.relative_to(MULTI)),keys=[h['key'] for h in meta['stages']],
                  source=sha(bundle/'summary.json'),runtime=rt.name,profile=os.environ['BK_DRIVE'],
                  physical_execution_authorized=False)
    emit(run/'manifest.json',manifest)
    bind(run,rt,0)
    print('MULTI_PREFLIGHT',manifest,flush=True)

if __name__=='__main__':
    from bk_source import verify as verify_release
    verify_release()
    prepare(Path(os.environ['G2_OUT']),Path(os.environ['G2_RT']),MULTI/os.environ['PLAN_NAME'])

