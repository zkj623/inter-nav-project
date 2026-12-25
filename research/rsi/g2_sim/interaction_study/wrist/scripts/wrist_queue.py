"""One sequential, restartable physical queue per GPU. Never repeat a scored failure."""
import sys,os
sys.path.insert(0,os.environ['VI'])
from vcommon import *
A=V
STUDY=None

import argparse,subprocess as sp,time,shutil,fcntl
def available(gpus):
    for g in gpus:
        assert g in (3,6,1,5,2,0,7,4)
        row=sp.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
        m,u=map(int,row.split(','))
        if m<=21000 or u>10:continue
        lock=Path(os.environ['O'])/f'gpu{g}_simulation.lock'
        with lock.open('r') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            return g
def test_one(mode,tid,devices):
    import re
    assert re.fullmatch('[a-z0-9_]+',mode) and tid in rooms and __debug__
    design=read(A/'protocol/layouts.json')
    assert mode.split('_')[-1]in ('f','r') and design['queue']==sha(Path(__file__))
    assert design['simulation_only'] is True
    spec=V/'protocol'/(mode+'.json')
    assert sha(spec)==read(V/'protocol/sets'/(mode[:-2]+'.json'))['protocols'][mode]
    manifest=read(spec)
    assert manifest['name']==mode
    server=V/manifest['server']
    assert all(sha(V/p)==h for p,h in manifest['files'].items())
    assert sha(ROOT/'scripts/transfer_live.py')==manifest['runner'] and sha(ck)==cksha
    source=R/raw_task(tid);c=read(source/'request.json')['episode'].copy()
    sf=R/room(tid);info=read(sf/'meta.json')
    assert info['gate']['status']=='review_nominal_in_simulation' and info['task']==tid
    assert info['prepared']==sha(sf/'room.usdc')
    base=mode+'_'+tid.lower().replace('-','')
    for attempt in range(1,13):
        key=base+'_'+str(attempt)
        out=V/'runs'/key
        if (out/'summary.json').exists():
            assert read(out/'summary.json')['vision_config_sha']==sha(spec)
            print('EXISTS',key,flush=True)
            return
        if out.exists():
            assert (out/'infrastructure.json').exists() and not list((out/'trials').rglob('result.json')),key
            continue
        for wait in range(720):
            if (V/'PAUSE').is_file():sys.exit('stop between jobs')
            if shutil.disk_usage(V).free<350*2**30:raise RuntimeError('Keep 350 GiB headroom')
            # Use one dedicated subset per queue, no locking until the simulation wrapper starts.
            memory=int(next(t.split()[1]for t in Path('/proc/meminfo').read_text().splitlines()if t.startswith('MemAvailable:')))/2**20
            slot=available(devices)if memory>110 else None
            if slot is not None:break
            if wait%20==0:print('WAIT_FREE',key,wait,flush=True)
            time.sleep(30)
        else:raise RuntimeError('Stop after 6 hours waiting for free capacity')
        (out/'trials').mkdir(parents=True);(out/'init').mkdir()
        c=read(source/'request.json')['episode'].copy()
        src=source/'init/basket_woven.json'
        assert sha(src)==c['plan_sha256']
        assert manifest['params']['probe']=='pose_study'
        dx,lateral=[a/1000 for a in design['offsets_mm'][mode[-1]][tid]]
        assert abs(lateral)<=.015 and abs(dx)<=.045
        assert not info['gate']['physical_execution_authorized']
        assert min(math.dist(a['xyz'][:2],info['actors'][0]['xyz'][:2]) for a in info['actors'][1:])>.75
        if lateral==dx==0:
            shutil.copyfile(src,out/'init/basket_woven.json')
        else:
            task=read(src)
            plan=task['plans'][c['candidate']]
            assert abs(plan['object_position'][0]-.62248)<.0001 and abs(plan['object_position'][1])<.0001
            plan['object_position'][0]+=dx
            plan['object_position'][1]+=lateral
            if 'relative_xyz_m' in plan['collection_placement']: plan['collection_placement']['relative_xyz_m']=list(plan['object_position'])
            save(out/'init/basket_woven.json',task)
            c['xy_yaw'][0]+=100.*dx
            c['xy_yaw'][1]+=100.*lateral
            c['plan_sha256']=sha(out/'init/basket_woven.json')
        assert c['plan_sha256']==design['plan'][mode[-1]][tid]
        c.update(id=key,group=mode,pose_group=tid)
        save(out/'request.json',dict(episode=c,protocol=sha(sf/'meta.json'),scenario=tid,study=sha(A/'protocol/layouts.json')))
        env=dict(os.environ,G2_JOB=key,G2_PLACEMENT='custom',VSLOT='gpu'+str(slot),VISION_GPU=str(slot),
                 OVERLAY=sf.name,OVERLAY_SHA=sha(sf/'meta.json'),VISION_MODE=mode,VISION_SPEC=sha(spec),
                 VISION_SERVER=str(server),VISION_SERVER_SHA=sha(server),CACHE_SLOT='act')
        print('START',key,'gpu',slot,time.time(),flush=True)
        with (out/'launch.log').open('x')as f:
            rc=sp.run(['bash',str(V/'env/disk.sh'),os.environ['PY'],'-u','-B',str(V/'scripts/wrist_episode.py'),key,'wb19c'],
                      cwd=ROOT,env=env,stdout=f,stderr=sp.STDOUT).returncode
        if rc:
            save(out/'infrastructure.json',dict(rc=rc,t=time.time(),partial=bool(list(out.rglob('result.json')))))
            if 'NO_FREE_GPU'in(out/'launch.log').read_text():time.sleep(15);continue
            raise RuntimeError('Inspect '+key)
        s=read(out/'summary.json');t=out/'trials'/s['trial'];d=read(t/'result.json')
        assert s['sim_rc']==0 and d['source_sha256']==manifest['runner']
        assert s['server']==sha(server) and s['episode']['plan_sha256']==sha(out/'init/basket_woven.json') and s['policy_calls']>0
        assert d['robot_fixed_to_world'] and not d['object_attachment'] and d['room_condition']['task']==tid and d['room_condition']['stage']==info['prepared']
        assert d['policy_evaluation']['execute_steps']==10 and not d.get('light_diagnostic')
        planned=read(out/'init/basket_woven.json')['plans'][0]['object_position']
        assert math.dist(planned[:2],d['settled_room_target'][:2])<.010
        passed=s['complete_success']and not d['room_extra']
        save(out/'audit.json',dict(verified=True,room_extra=d['room_extra'],passed=bool(passed),mode=mode,task=tid,
              strict=bool(passed and s['strict_3s_hold']),code=sha(t/'result.json'),spec=sha(spec)))
        print('END',key,'pass',passed,s['strict_3s_hold'],s['failure'],s['policy_calls'],round(s['max_lift_m'],4),d['room_extra'],round(s['wall_s']),flush=True)
        return
    raise RuntimeError(base)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('groups',help='Comma-separated frozen conditions')
    parser.add_argument('--slots',default='3,6,1,5,2,0,7,4')
    parser.add_argument('--lane',required=True,choices=['a','b'])
    parser.add_argument('--rooms',default=','.join(rooms))
    parser.add_argument('--directions',default='fr')
    a=parser.parse_args()
    assert __debug__
    keys=a.groups.split(',')
    layout=read(V/'protocol/layouts.json')
    placements=layout['order'][a.lane]
    assert set(a.directions)<=set('fr')and set(a.rooms.split(','))<=set(rooms)
    assert all((V/'protocol/sets'/(name+'.json')).is_file()for name in keys)
    with (V/'state'/('lane_'+a.lane+'.lock')).open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for j,(t,sign)in enumerate(placements):
            if t not in a.rooms.split(',') or sign not in a.directions:continue
            for name in (keys if j%2==0 else keys[::-1]):
                test_one(name+'_'+sign,t,list(map(int,a.slots.split(','))))
        print('FINISHED',keys,a.lane,flush=True)
if __name__=='__main__':main()
