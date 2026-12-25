"""Data-volume harness. Never write into the upstream plans, trials, or caches."""
import collections, json, os, pathlib, re, time, subprocess as sp, sys, shutil
from pathlib import Path
import numpy as np
from dataset import read,save,sha,table,L,X,C,TR,TARGET
from align import decide

R=L/'results'
PROTO=R/'protocol'
P='66d62dc25a5a11631c5cc44fe3d226299355a36950712aa38041b2d7f419f046'
def verify():
    assert sha(PROTO/'protocol.json')==P and __debug__
    conf=read(PROTO/'protocol.json')
    assert all(sha(L/name)==d for name,d in conf['hashes'].items())
    return conf
def base_frame(job):
    images=list((R/job/'trials').rglob('head_front_raw_probe.jpg'))
    if len(images)!=1:raise ValueError((job,'frame count',len(images)))
    return images[0]
def make_decision(job,record):
    # The input function has no argument containing the intended pose or the outcome.
    frame=base_frame(job)
    verdict=decide(frame,read(R/'data01/camera.json'),read(R/'fit01/weights.json'))
    verdict.update(frame_sha=sha(frame),policy_sha=sha(R/'fit01/weights.json'),spec_sha=P)
    if record.is_file():
        old=read(record)
        assert old['actions']==verdict['actions'] and old['frame_sha']==verdict['frame_sha']
        assert np.allclose(old['estimated_cm'],verdict['estimated_cm'],atol=1e-8,rtol=0.)
        return old
    save(record,verdict)
    return verdict
def prepare(folder,conf,case,kind,earlier=None):
    key=case['id'];xy=np.array(case['start_cm'])
    if kind=='center':
        assert earlier is not None
        xy=xy-np.array(earlier['ask_shift_cm'])+np.array(case['error_cm'])
    else:assert kind=='direct'
    target=np.array(conf['origin'],dtype=float)
    target[:2]+=xy/100
    plan=read(PROTO/'template.json')
    p=plan['plans'][0]
    # Keep the same home, locked body, grasp metadata and collision properties.
    # Only initialization differs; ACT uses current qpos/images, no goal coordinates.
    p['object_position']=target.tolist()
    p['collection_placement']={'asset':TARGET,'group_id':key,'index':int(key[1:]),
        'dx_m':float(xy[0]/100),'dy_m':float(xy[1]/100),'dyaw_deg':0.,'radial_m':float(np.linalg.norm(xy)/100),
        'new_object_position_m':target,'original_object_position_m':conf['origin'],
        'original_object_yaw_deg':90.,'new_object_yaw_deg':90.,'seed':conf['seed'],
        'scope':'Fixed-base ACT only. Initialization before reset. No expert commands or navigation.'}
    planfile=folder/'init'/'basket_woven.json'
    save(planfile,plan)
    a=dict(conf['template'])
    a.update(id=key+'_'+kind,pose_group=key,origin='prospective',cohort=case['stratum'],regime='prospective',
             xy_yaw=[*xy,0.],plan_sha256=sha(planfile))
    save(folder/'request.json',dict(episode=a,scenario=key,kind=kind,protocol=P))
    return a

def ready():
    import fcntl
    if shutil.disk_usage(L).free<350*2**30:raise RuntimeError('Disk headroom below 350 GiB')
    for g in [3,4,0,1,2]:
        vals=sp.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free,utilization.gpu',
                              '--format=csv,noheader,nounits'],text=True,timeout=20)
        mem,util=map(int,vals.strip().split(','))
        if mem>21000 and util<=10:
            with (Path(os.environ['O'])/f'gpu{g}_simulation.lock').open('r')as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                return True
    return False
def result_ok(folder):
    r=read(folder/'summary.json')
    assert r['sim_rc']==0 and r['episode']==read(folder/'request.json')['episode']
    assert r['policy']=='wb19c' and r['sha256']==read(PROTO/'protocol.json')['policy_sha']
    assert r['policy_calls']>0 and r['executed_per_call']==10
    return r
def perform(conf,case,kind,earlier=None):
    label=case['id']+'_'+kind
    for retry in range(1,6):
        job=label+f'_v{retry}'
        folder=R/job
        if (folder/'summary.json').exists():
            meta=result_ok(folder)
            return job,meta
        if folder.exists():
            # Only abandoned infrastructure attempts can be superseded. Never retry a scored failure.
            assert (folder/'failed.json').is_file() and not list((folder/'trials').rglob('result.json')),job
            continue
        for i in range(240):
            if (L/'STOP_AFTER_CURRENT').exists():sys.exit('Stopped before '+label)
            if ready():break
            if i%12==0:print('WAIT_FREE_GPU',label,i,flush=True)
            time.sleep(30)
        else:sys.exit('No free GPU in two hours')
        (folder/'trials').mkdir(parents=True)
        c=prepare(folder,conf,case,kind,earlier)
        env=dict(os.environ,G2_JOB=job,G2_PLACEMENT='custom',CACHE_SLOT='act')
        cmd=['bash','scripts/disk.sh',os.environ['PY'],'-u','-B','scripts/paired.py',c['id'],'wb19c']
        print('START',job,time.time(),flush=True)
        with (folder/'launch.log').open('x')as log:
            rc=sp.run(cmd,env=env,cwd=L,stdout=log,stderr=sp.STDOUT).returncode
        if rc:
            save(folder/'failed.json',dict(returncode=rc,time=time.time()))
            if 'NO_FREE_GPU' in (folder/'launch.log').read_text():
                time.sleep(20);continue
            raise RuntimeError('Infrastructure: '+job)
        r=result_ok(folder)
        print('END',job,r['complete_success'],r['failure'],round(r['wall_s'],2),flush=True)
        return job,r
    raise RuntimeError(label)
def main():
    import fcntl
    fd=(L/'logs/pair.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    conf=verify()
    count=int(sys.argv[1]);assert 1<=count<=len(conf['cases'])
    if not (R/'repro01/summary.json').is_file():raise ValueError('first verify reference trial')
    for case in conf['cases'][:count]:
        tag=case['id']
        a,ra=perform(conf,case,'direct')
        d=make_decision(a,R/'decisions'/(tag+'.json'))
        b,rb=perform(conf,case,'center',d)
        record=R/'pairs'/(tag+'.json')
        result=dict(spec=P,id=tag,direct=a,center=b,actions=d['actions'],
                    primary=b if d['actions']['grpo']else a,
                    decision=sha(R/'decisions'/(tag+'.json')),
                    direct_sha=sha(R/a/'summary.json'),center_sha=sha(R/b/'summary.json'))
        if record.exists():assert read(record)==result
        else:save(record,result)
        print('PAIR',tag,ra['complete_success'],rb['complete_success'],d['actions']['grpo'],flush=True)
    print('COMPLETE',count,flush=True)
if __name__=='__main__':main()
