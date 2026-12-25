"""Run one fixed-base diagnostic per distinct planner geometry as an independent batch."""
from dataset import *
from probe import verify,ready,result_ok
from score import score
import os,time,subprocess as sp,fcntl,sys
R=L/'results'
P='92ba8c5371c9a109434299fd9ad481839d57f9bf313ee1d103c9f11c8ab7afbc'
def make(key,pos,folder,proto,conf):
    origin=conf['origin']
    assert sha(R/'protocol/template.json')==proto['template_sha']
    t=read(R/'protocol/template.json')
    p=t['plans'][0]
    p['object_position']=[pos['target_x_m'],pos['target_y_m'],origin[2]]
    p['object_yaw_deg']=pos['yaw']
    p['collection_placement']=dict(asset=TARGET,group_id=key,dx_m=pos['dx_cm']/100.,dy_m=0.,
        dyaw_deg=pos['yaw']-90.,new_object_position_m=p['object_position'],original_object_position_m=origin,
        new_object_yaw_deg=pos['yaw'],scope='Fixed base single station diagnostic. No rollout with a mobile base.')
    path=folder/'init/basket_woven.json';save(path,t)
    c=dict(conf['template'],id=key,cohort='diagnostic',regime='planner_station',origin='station',pose_group=key,
            xy_yaw=[pos['dx_cm'],0.,pos['yaw']-90.],plan_sha256=sha(path))
    save(folder/'request.json',dict(episode=c,scenario=key,kind='diagnostic',protocol=P))
def report():
    proto=read(R/'stations/protocol.json')
    tt=[]
    for key,p in proto['positions'].items():
        paths=list(R.glob(key+'_v*/summary.json'));assert len(paths)==1
        folder=paths[0].parent
        z=result_ok(folder)
        raw=folder/'trials'/z['trial']
        r=read(raw/'result.json')
        assert r['robot_fixed_to_world'] and not r['object_attachment']and r['policy_evaluation']['execute_steps']==10
        assert z['sha256']==proto['sha256'] and abs(r['plan']['object_position'][0]-p['target_x_m'])<1e-9
        assert p['yaw']==r['plan']['object_yaw_deg']
        assert all(v==z[k]for k,v in score(raw,z['episode'],z['sha256']).items())
        row=dict(job=folder.name,**p,**{k:z[k]for k in ('complete_success','strict_3s_hold','harness_success','policy_calls','failure','max_lift_m','nonhand_collision','gpu')})
        tt.append(row)
    table(R/'stations/stations.csv',tt)
def main():
    file=(L/'logs/stations.lock').open('a');fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    conf=verify()
    assert read(R/'repro01/summary.json')['complete_success']
    assert sha(R/'stations/protocol.json')==P
    proto=read(R/'stations/protocol.json')
    for key,p in proto['positions'].items():
        for retry in range(1,6):
            job=f'{key}_v{retry}'
            folder=R/job
            if (folder/'summary.json').exists():
                result_ok(folder)
                break
            if folder.exists():
                assert (folder/'failed.json').exists()and not list((folder/'trials').rglob('result.json'))
                continue
            for i in range(180):
                if (L/'STOP_AFTER_CURRENT').exists():raise RuntimeError('stop requested')
                if ready():break
                if i%20==0:print('WAIT_FREE_GPU',job,i)
                time.sleep(30)
            else:raise RuntimeError('no free GPU')
            print('START',job,flush=True)
            (folder/'trials').mkdir(parents=True)
            make(key,p,folder,proto,conf)
            env=dict(os.environ,G2_JOB=job,G2_PLACEMENT='custom',CACHE_SLOT='stations')
            with (folder/'launch.log').open('x') as log:
                rc=sp.run(['bash','scripts/station_disk.sh',os.environ['PY'],'-B','-u','scripts/station_episode.py',key,'wb19c'],env=env,cwd=L,stdout=log,stderr=sp.STDOUT).returncode
            if rc:
                save(folder/'failed.json',dict(rc=rc))
                if 'NO_FREE_GPU'in(folder/'launch.log').read_text():time.sleep(20);continue
                raise RuntimeError(job)
            d=result_ok(folder)
            print('END',job,d['complete_success'],d['strict_3s_hold'],d['failure'],round(d['max_lift_m'],4),flush=True)
            break
        else:raise RuntimeError(job)
    report()
if __name__=='__main__':main()
