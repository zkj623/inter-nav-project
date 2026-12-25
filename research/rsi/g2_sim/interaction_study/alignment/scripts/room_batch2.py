"""Single transfer test. All resources and outputs are isolated from upstream workspaces."""
import os,time,subprocess as sp,fcntl,sys
from pathlib import Path
from dataset import L,read,save,sha
from probe import verify,ready,result_ok
R=L/'results'
def main():
    tag='room_s01t08_v2'
    source=R/tag
    info=read(source/'meta.json')
    assert info['task']=='S01-T08'and info['gate']['track']=='B03'
    spec=verify()
    stamp=sha(source/'meta.json')
    fd=(L/'logs/room.lock').open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for j in range(180):
        if (L/'STOP_AFTER_CURRENT').is_file():raise RuntimeError('stop requested')
        if ready():break
        if j%20==0:print('WAIT_FREE_GPU',j)
        time.sleep(30)
    else:raise RuntimeError('no free GPU')
    job=sys.argv[1]
    assert job.startswith('scene08')and job.isalnum()
    trial=R/job;(trial/'trials').mkdir(parents=True)
    p=read(R/'protocol/template.json');target=info['actors'][0];candidate=p['plans'][0]
    assert len(p['plans'])==1 and abs(target['yaw']-90.)<.01
    candidate['object_position']=target['xyz']
    candidate['object_yaw_deg']=target['yaw']
    candidate['collection_placement']=dict(scope='S01 at ACT nominal stance, predetermined from B03, no base motion',relative_xyz_m=target['xyz'],yaw_deg=target['yaw'])
    filename=trial/'init/basket_woven.json'
    save(filename,p)
    c=dict(spec['template'],id=job,cohort='G2_S01',regime='task_transfer',origin='S01-T08',pose_group=job,
           xy_yaw=[100*(target['xyz'][0]-spec['origin'][0]),100*target['xyz'][1],target['yaw']-90.],plan_sha256=sha(filename))
    save(trial/'request.json',dict(protocol=stamp,kind='actual_room_fixed',episode=c,scenario='S01-T08'))
    env=dict(os.environ,G2_JOB=job,G2_PLACEMENT='custom',CACHE_SLOT='act')
    print('START',job,flush=True)
    cmd=['bash','scripts/disk.sh',os.environ['PY'],'-B','-u','scripts/room_episode2.py',job,'wb19c']
    with (trial/'launch.log').open('x')as f:
        sp.run(cmd,env=env,cwd=L,stdout=f,stderr=sp.STDOUT,check=True)
    z=result_ok(trial)
    a=read(trial/'trials'/z['trial']/'result.json')
    assert a['room_condition']['stage']==info['prepared'] and a['robot_fixed_to_world']
    assert a['source_sha256']==sha(L/'scripts/room_runner2.py')
    audit={k:z[k]for k in ('complete_success','strict_3s_hold','harness_success','failure','max_lift_m','policy_calls','nonhand_collision')}
    for k in ('room_support','room_extra','max_room_impulse','settled_room_target','hold_four_finger_contact_fraction'):audit[k]=a.get(k)
    audit.update(scope='S01 fixed-base at a planner-predicted station; no base commands or end-to-end route',job=job,passed=bool(z['complete_success']and not a['room_extra']),sha=sha(trial/'summary.json'))
    save(trial/'audit.json',audit)
    print('END',audit,flush=True)
if __name__=='__main__':main()
