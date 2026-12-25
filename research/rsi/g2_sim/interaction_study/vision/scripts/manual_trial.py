"""Explicit, separate manual example. Never adds this rollout to the frozen study."""
from vcommon import *
import argparse,subprocess as sp,time,shutil,fcntl
def available(gpus):
    for g in gpus:
        assert 0<=g<=4
        row=sp.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
        m,u=map(int,row.split(','))
        if m<=21000 or u>10:continue
        lock=Path(os.environ['O'])/f'gpu{g}_simulation.lock'
        with lock.open('r') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            return g
def test_one(mode,tid,devices,tag,run):
    import re
    assert re.fullmatch('[a-z0-9_]+',mode) and tid in rooms and __debug__
    spec=V/'protocol'/(mode+'.json')
    manifest=read(spec)
    assert manifest['name']==mode
    server=V/manifest['server']
    assert all(sha(V/p)==h for p,h in manifest['files'].items())
    assert sha(ROOT/'scripts/transfer_live.py')==manifest['runner'] and sha(ck)==cksha
    source=R/raw_task(tid);c=read(source/'request.json')['episode'].copy()
    sf=R/room(tid);info=read(sf/'meta.json')
    assert info['gate']['status']=='review_nominal_in_simulation' and info['task']==tid
    assert info['prepared']==sha(sf/'room.usdc')
    assert re.fullmatch('[a-z0-9]{2,15}',tag)
    base='custom_'+tag+'_'+mode+'_'+tid.lower().replace('-','')
    assert not manifest['params'].get('probe')
    if not run:
        print('preflight only',base,'scene',info['prepared'][:12],'configuration',sha(spec)[:12]);return
    for attempt in range(1,2):
        key=base+'_'+str(attempt)
        out=V/'runs'/key
        if (out/'summary.json').exists():
            assert read(out/'summary.json')['vision_config_sha']==sha(spec)
            print('EXISTS',key,flush=True)
            return
        if out.exists():
            assert (out/'infrastructure.json').exists() and not list((out/'trials').rglob('result.json')),key
            continue
        for wait in range(1):
            if (V/'PAUSE').is_file():sys.exit('stop between jobs')
            if shutil.disk_usage(V).free<350*2**30:raise RuntimeError('Keep 350 GiB headroom')
            slot=available(devices)
            if slot is not None:break
            if wait%20==0:print('WAIT_FREE',key,wait,flush=True)
            break
        if slot is None:raise RuntimeError('Select an idle GPU 0-4 with sufficient memory and a free lab lock')
        (out/'trials').mkdir(parents=True);(out/'init').mkdir()
        src=source/'init/basket_woven.json'
        assert sha(src)==c['plan_sha256']
        shutil.copyfile(src,out/'init/basket_woven.json')
        c.update(id=key,group=mode,pose_group=tid)
        save(out/'request.json',dict(episode=c,protocol=sha(sf/'meta.json'),scenario=tid))
        env=dict(os.environ,G2_JOB=key,G2_PLACEMENT='custom',VSLOT='gpu'+str(slot),VISION_GPU=str(slot),
                 OVERLAY=sf.name,OVERLAY_SHA=sha(sf/'meta.json'),VISION_MODE=mode,VISION_SPEC=sha(spec),
                 VISION_SERVER=str(server),VISION_SERVER_SHA=sha(server),CACHE_SLOT='act')
        print('START',key,'gpu',slot,time.time(),flush=True)
        with (out/'launch.log').open('x')as f:
            rc=sp.run(['bash',str(V/'env/disk.sh'),os.environ['PY'],'-u','-B',str(V/'scripts/run_episode.py'),key,'wb19c'],
                      cwd=ROOT,env=env,stdout=f,stderr=sp.STDOUT).returncode
        if rc:
            save(out/'infrastructure.json',dict(rc=rc,t=time.time()))
            if 'NO_FREE_GPU'in(out/'launch.log').read_text():time.sleep(15);continue
            raise RuntimeError('Inspect '+key)
        s=read(out/'summary.json');t=out/'trials'/s['trial'];d=read(t/'result.json')
        assert s['sim_rc']==0 and d['source_sha256']==manifest['runner']
        assert s['server']==sha(server) and s['episode']['plan_sha256']==sha(src) and s['policy_calls']>0
        assert d['robot_fixed_to_world'] and not d['object_attachment'] and d['room_condition']['task']==tid and d['room_condition']['stage']==info['prepared']
        assert d['policy_evaluation']['execute_steps']==10 and not d.get('light_diagnostic')
        passed=s['complete_success']and not d['room_extra']
        save(out/'audit.json',dict(verified=True,room_extra=d['room_extra'],passed=bool(passed),mode=mode,task=tid,
              strict=bool(passed and s['strict_3s_hold']),code=sha(t/'result.json'),spec=sha(spec)))
        print('END',key,'pass',passed,s['strict_3s_hold'],s['failure'],s['policy_calls'],round(s['max_lift_m'],4),d['room_extra'],round(s['wall_s']),flush=True)
        return
    raise RuntimeError(base)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',default='lead',choices=['raw','roi','seg','dr','joint','lead','filter','lead_first','lead_proprio'])
    p.add_argument('--task',default='S01-T08',choices=rooms)
    p.add_argument('--gpu',type=int,required=True,choices=range(5))
    p.add_argument('--tag',required=True,help='fresh lowercase letters and digits only')
    p.add_argument('--run',action='store_true',help='launch one Isaac trial, with a new output name')
    a=p.parse_args()
    test_one(a.mode,a.task,[a.gpu],a.tag,a.run)
