"""Final paired room ledger, independent of the 24 open-space pose pairs."""
import os,sys,hashlib,math,json,csv
from pathlib import Path
import numpy as np, h5py, cv2
from dataset import read,save,sha,rows,table,L
from score import score
from score_open import score as open_score
from quality import observation
from mkmeta import first
R=L/'results';reports=L/'reports'
cfg=read(R/'transfer/config.json')
target=np.load(R/'reference_action/absolute.npy')
source=R/'station_nominal_90_v1'
with h5py.File(next(source.rglob('episode.partial.hdf5')),'r') as h:
    initial=h['observations/qpos'][0]
    assert np.array_equal(h['action'][:],target) and target.shape==(1600,16)
assert sha(R/'reference_action/absolute.npy')==cfg['ref']
def case_result(job,mode,task):
    path=R/job
    f=next((path/'trials').rglob('result.json'))
    raw=read(f);trial=f.parent
    meta=read(R/('room_'+task.lower().replace('-','')+'_v2')/'meta.json')
    assert raw['room_condition']['task']==task and raw['room_condition']['stage']==meta['prepared']
    assert meta['gate']['status']=='review_nominal_in_simulation' and meta['actors'][0]['dist']<.005
    assert raw['robot_fixed_to_world'] and not raw['object_attachment'] and not raw.get('light_diagnostic')
    assert raw['anchor_m']==.0404
    c=read(path/'request.json')['episode']
    plan=path/'init/basket_woven.json';assert sha(plan)==c['plan_sha256']
    live=mode=='live'
    frames=(len(raw['policy_evaluation']['inference_calls'])if 'policy_evaluation'in raw else 0) if live else raw.get('open_loop_evaluation',{}).get('frames',0)
    out=dict(job=job,task=task,condition=mode,object_local=meta['gate']['track'],actor=meta['actors'][0]['path'].split('/')[-1],
          initial_match_mm=meta['actors'][0]['dist']*1000,enabled_colliders=meta['colliders'],scene=meta['prepared'],
          plan_sha=sha(plan),code=raw['source_sha256'],source_sha=sha(f),ready=int(frames>0),
          extra_room_points=raw['room_extra'],peak_other_ns=raw['max_room_impulse'],
          prep_error=raw.get('prepared_max_tracking_error_rad'),physical_execution_authorized=0)
    if task!='S01-T08':
        a=read(R/'transfer'/(job+'.json'))
        assert a['source']==sha(f) and a['task']==task
    if not frames:
        assert raw['failure'] not in (None,'HARNESS_ERROR')
        return {**out,**dict(commands=0,calls=0,peak_lift_m=0.,complete=0,strict=0,terminal=0,passed=0,failure=raw['failure'],nonhand=None,
                       initial_q_error=None,target_delta=None,finger_peak=None,mae_14arm=None,mean_raw=None,exposure_gate=None)}
    assert raw.get('settled_room_target') and math.dist(raw['settled_room_target'][:2],[.622480499,0])<.003
    z=(score(trial,c,cfg['policy'])if live else open_score(trial,c,cfg['ref']))
    with h5py.File(trial/'episode.partial.hdf5','r')as h:
        a=h['action'][:];q=h['observations/qpos'][0]
    steps=len(a)
    assert steps<=1600
    cmd=target[:steps]
    delta=np.max(np.abs(a-cmd))
    img=cv2.imread(str(trial/'head_front_raw_probe.jpg'))
    pred=observation(img,read(R/'photo01/rank.json'),read(R/'quality/quality.json'))
    samp=read(trial/'samples.json')
    if not live:
        assert not z['policy_calls']and z['executed']==steps and delta<.001
        assert 'policy_evaluation'not in raw
    else:
        assert raw['policy_evaluation']['sha256']==cfg['policy']and raw['policy_evaluation']['execute_steps']==10
    return {**out,**dict(commands=steps,calls=z['policy_calls'],peak_lift_m=z['max_lift_m'],complete=int(z['complete_success']),
              strict=int(z['strict_3s_hold']and z['complete_success']),terminal=int(z['harness_success']),
              passed=int(z['complete_success'] and raw['room_extra']==0),failure=z['failure']or'',nonhand=int(z['nonhand_collision']),
              initial_q_error=float(abs(q-initial).max()),target_delta=float(delta),
              finger_peak=max(sum(v>=.5 for v in s['finger_forces'].values())for s in samp),
              mae_14arm=float(abs(a[:,:14]-cmd[:,:14]).mean()),mean_raw=float(img.mean()),exposure_gate=int(pred['valid']))}

def run():
    allrows=[]
    for task in ['S01-T08']+cfg['tasks']:
        prefix='extra_'+task.lower().replace('-','')+'_'
        a=case_result('scene0803'if task=='S01-T08'else prefix+'live','live',task)
        b=case_result('s01open01'if task=='S01-T08'else prefix+'open','open',task)
        assert a['plan_sha']==b['plan_sha']and a['scene']==b['scene']
        print(task,[(z['condition'],z['ready'],z['passed'],round(z['peak_lift_m'],5),z['failure'],z['extra_room_points'],round(z['mean_raw']or 0.,1))for z in [a,b]],flush=True)
        allrows.extend([a,b])
    table(reports/'rooms.csv',allrows)
    print('passed',[(k,sum(u['passed']for u in allrows if u['condition']==k))for k in ('live','open')])
if __name__=='__main__':run()
