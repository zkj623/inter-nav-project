"""Fixed six-case extension, one queue per slot. Record all rejections including pre-policy failures."""
import sys,os,subprocess as sp,time,fcntl,shutil
from pathlib import Path
from dataset import *
from probe import verify
from score import score as live_score
from score_open import score as open_score

R=L/'results'
D=L/'scripts'
TEMPS={'S03-T06':'S03','S04-T07':'S04','S05-T03':'S05'}
def lock_config():
    conf=verify()
    assert read(R/'s01open01/summary.json')['complete_success']
    # Use all three passing sites from outside the adaptation room.
    assert set(r['task']for r in rows(R/'gate/gate.csv')if r['status']=='review_nominal_in_simulation')==set(TEMPS)|{'S01-T08'}
    protocol=dict(tasks=list(TEMPS),source_task='S01-T08',conditions=['live','open'],origin=conf['origin'],
        frozen_controller=sha(D/'transfer_live.py'),open_controller=sha(D/'transfer_open.py'),
        ref=sha(R/'reference_action/absolute.npy'),policy=conf['policy_sha'],code=sha(Path(__file__)),
        input=sha(R/'gate/gate.csv'),lamp=False,anchor=.0404,
        scope='post-hoc interface transfer, no motion replanning, exactly two controllers at a single prescribed nominal pose in each new room.')
    save(R/'transfer/config.json',protocol)
    print('transfer protocol',protocol['tasks'])
def available(gpus):
    if shutil.disk_usage(L).free<350*2**30:raise RuntimeError('data volume capacity')
    for g in gpus:
        info=sp.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=20)
        m,v=map(int,info.strip().split(','))
        if m<=21000 or v>10:continue
        lock=(Path(os.environ['O'])/f'gpu{g}_simulation.lock').open('r')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:lock.close();continue
        return g,lock
    return -1,None

def run(tid,kind,slots,wrapper):
    cfg=read(R/'transfer/config.json')
    assert cfg['code']==sha(Path(__file__)) and kind in cfg['conditions']and tid in cfg['tasks']
    stem=tid.lower().replace('-','')
    key='extra_'+stem+'_'+kind
    overlay='room_'+stem+'_v2'
    sf=R/overlay
    meta=read(sf/'meta.json'); gate=read(R/'gate/tasks'/(tid+'.json'))
    assert meta['gate']==gate and gate['status']=='review_nominal_in_simulation'
    assert meta['prepared']==sha(sf/'room.usdc') and meta['task']==tid
    first=meta['actors'][0]
    assert first['dist']<.005 and abs(first['yaw']-90.)<1.
    assert cfg['frozen_controller']==sha(D/'transfer_live.py') and cfg['open_controller']==sha(D/'transfer_open.py')
    assert cfg['ref']==sha(R/'reference_action/absolute.npy')
    if (R/'transfer'/(key+'.json')).exists():
        print('completed',key);return
    for i in range(240):
        if (L/'STOP_AFTER_CURRENT').is_file():raise RuntimeError('stop requested')
        gpu,lock=available(slots)
        if gpu>=0:break
        if i%20==0:print('WAIT',key,i)
        time.sleep(30)
    else:raise RuntimeError('no free GPU')
    try:
        out=R/key;out.mkdir()
        (out/'trials').mkdir()
        p=read(R/'protocol/template.json')
        actor=p['plans'][0]
        actor.update(object_position=first['xyz'],object_yaw_deg=first['yaw'],
               collection_placement=dict(scope='nominal fixed station, no motion',task=tid,relative_xyz_m=first['xyz']))
        dest=out/'init/basket_woven.json';save(dest,p)
        c=dict(read(R/'protocol/protocol.json')['template'],id=key,origin=tid,regime='station',cohort='external_room',
              pose_group=stem,plan_sha256=sha(dest),xy_yaw=[100*(first['xyz'][0]-cfg['origin'][0]),100*first['xyz'][1],first['yaw']-90.])
        save(out/'request.json',dict(protocol=sha(sf/'meta.json'),episode=c,kind=kind,scenario=tid))
        env=dict(os.environ,G2_JOB=key,G2_PLACEMENT='custom',CACHE_SLOT='stations' if wrapper=='station_disk.sh'else 'act',
                 OVERLAY=overlay,OVERLAY_SHA=sha(sf/'meta.json'),G2_SLOTS=str(gpu))
        env.pop('CUDA_VISIBLE_DEVICES',None)
        if kind=='live':
            cmd=[os.environ['PY'],'-B','-u','scripts/transfer_episode.py',key,'wb19c']
            # transfer_episode takes the same shared slot lock itself.
            lock.close()
        else:
            cmd=[os.environ['PY'],'-B','-u',str(D/'transfer_open.py'),'--asset',TARGET,
                 '--plan-dir',c['plan'],'--candidate','0','--gpu',str(gpu),'--run',key,
                 '--checkpoint',str(R/'reference_action/absolute.npy'),'--policy-url','unused','--duration','80','--execute','10']
        print('START',tid,kind,gpu,flush=True)
        log=out/('launch.log' if kind=='live'else 'isaac.log')
        with log.open('x')as f:
            rc=sp.run(['bash',str(D/wrapper)]+cmd,cwd=L,env=env,stdout=f,stderr=sp.STDOUT,timeout=4300).returncode
        files=list((out/'trials').rglob('result.json'))
        assert len(files)==1,('no simulation record',key,rc)
        t=files[0].parent
        d=read(files[0])
        assert d['room_condition']['stage']==meta['prepared']and d['room_condition']['task']==tid
        assert d['source_sha256']==cfg['frozen_controller'if kind=='live'else'open_controller']
        assert d['robot_fixed_to_world'] and not d['object_attachment'] and not d.get('light_diagnostic')
        live=d.get('policy_evaluation',{})
        steps=len(live.get('inference_calls',[]))if kind=='live'else d.get('open_loop_evaluation',{}).get('frames',0)
        if steps:
            if kind=='live':result=live_score(t,c,cfg['policy'])
            else:result=open_score(t,c,cfg['ref'])
        else:
            assert d.get('failure')and d['failure']!='HARNESS_ERROR',str(d.get('error'))[:145]
            result=dict(complete_success=False,strict_3s_hold=False,harness_success=False,policy_calls=0,
                 max_lift_m=d['max_lift_m'],failure=d['failure'],nonhand_collision=None)
        audit=dict(job=key,task=tid,condition=kind,local=gate['track'],actor=first['path'].split('/')[-1],
             gpu=gpu,room_extra=d['room_extra'],room_support=d['room_support'],source=sha(files[0]),
             ready=int(steps>0),rc=rc,passed=int(result['complete_success']and not d['room_extra']),
             **{k:result[k]for k in ['complete_success','strict_3s_hold','harness_success','policy_calls','failure','max_lift_m','nonhand_collision']})
        save(R/'transfer'/(key+'.json'),audit)
        print('END',tid,kind,audit['ready'],audit['passed'],audit['failure'],audit['room_extra'],round(audit['max_lift_m'],5),flush=True)
    finally:
        if lock:lock.close()
def main():
    if sys.argv[1]=='freeze':
        lock_config();return
    branch=sys.argv[1];assert branch in ('a','b')
    f=(L/'logs'/('transfer'+branch+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if branch=='a':
        todo=[('S03-T06','live'),('S03-T06','open'),('S05-T03','live')]
        devices=[4,0,3];wrapper='disk.sh'
    else:
        todo=[('S04-T07','open'),('S04-T07','live'),('S05-T03','open')]
        devices=[2,1];wrapper='station_disk.sh'
    for tid,kind in todo:run(tid,kind,devices,wrapper)
if __name__=='__main__':main()
