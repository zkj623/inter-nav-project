"""Offline synthetic corpus. No queried policies, no evaluation-room images, no actuator interface."""
from vcommon import *
import fcntl,shutil,subprocess as sp,time
from run_matrix import available
def collect(tid,gpus):
    assert tid in {'S02-T05','S06-T06'}
    key='aux_'+tid[:3].lower()
    sf=V/'assets'/key;meta=read(sf/'meta.json')
    assert meta['task']==tid and meta['prepared']==sha(sf/'room.usdc')
    first=meta['actors'][0];assert abs(first['yaw']-90.)<1.
    dest=V/'runs'/key
    if (dest/'ready.json').is_file():return
    for i in range(240):
        device=available(gpus)
        if device is not None:break
        if i%10==0:print('WAIT',key)
        time.sleep(30)
    else:raise RuntimeError('No free GPU')
    lock=(Path(os.environ['O'])/f'gpu{device}_simulation.lock').open('r');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('AUX RENDER',key,device,flush=True)
    (dest/'trials').mkdir(parents=True)
    p=read(R/'protocol/template.json')
    p['plans'][0].update(object_position=first['xyz'],object_yaw_deg=first['yaw'],
                        collection_placement=dict(scope='sim only, training RGB, no task success metric'))
    (dest/'init').mkdir();save(dest/'init/basket_woven.json',p)
    env=dict(os.environ,G2_JOB=key,G2_PLACEMENT='custom',VSLOT='gpu'+str(device),CACHE_SLOT='act',
             OVERLAY=str(sf),OVERLAY_SHA=sha(sf/'meta.json'),VISION_SERVER=str(V/'env/upstream.py'))
    env.pop('CUDA_VISIBLE_DEVICES',None)
    reference=R/'reference_action/absolute.npy'
    assert sha(reference)==read(R/'reference_action/provenance.json')['actions']
    cmd=['bash',str(V/'env/disk.sh'),os.environ['PY'],'-B','-u',str(ROOT/'scripts/transfer_open.py'),'--asset','basket_woven',
         '--plan-dir','woven_xy90_20261217_v1/plans/xy17_w_002','--candidate','0','--gpu',str(device),'--run',key,
         '--checkpoint',str(reference),'--policy-url','unused','--duration','80.0','--execute','10']
    with (dest/'isaac.log').open('x')as f:
        ret=sp.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=sp.STDOUT,timeout=4500).returncode
    lock.close()
    f=next((dest/'trials').rglob('result.json'));z=read(f)
    assert ret==0 and z['source_sha256']==sha(ROOT/'scripts/transfer_open.py')
    r=dict(training_only=True,task=tid,room_sha=meta['prepared'],record_sha=sha(f),failure=z.get('failure'),
           frames=z.get('open_loop_evaluation',{}).get('frames',0),room_extra=z.get('room_extra'))
    save(dest/'ready.json',r);print('AUX END',r)
if __name__=='__main__':
 for t in sys.argv[1].split(','):collect(t,list(map(int,sys.argv[2].split(','))))
