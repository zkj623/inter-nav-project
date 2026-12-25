"""Independently check the original traces, including repeats. No extra simulation."""
import sys, itertools, json, math
from collections import Counter
import numpy as np
from dataset import *
from score import score

def reduce_one(directory,trial):
    t=read(directory/'result.json')
    ev=t['policy_evaluation']
    assert ev['sha256']==trial['sha256'] and t['robot_fixed_to_world'] and t['object_attachment'] is False
    track=read(directory/'samples.json')
    calls=[z['frame'] for z in ev['inference_calls']]
    assert calls and calls[0]==0
    fs=[[sum(v for n,v in t['finger_forces'].items()if n.startswith('gripper_'+side+'_')) for side in ('l_inner','l_outer','r_inner','r_outer')] for t in track]
    times=np.array([q['t']for q in track])
    h=np.array([q['lift_m'] for q in track])
    tilts=np.array([q['tilt_deg'] for q in track])
    force=np.asarray(fs)
    assert np.all(np.diff(times)>0) and np.isfinite(np.c_[h,times,tilts,force]).all()
    def first(mask):
        return float(times[np.flatnonzero(mask)[0]]) if np.any(mask)else None
    left=force[:,:2].sum(axis=1)>=.5;right=force[:,2:].sum(axis=1)>=.5
    last=times>=times[-1]-3.
    bilateral=left&right
    return dict(runner_sha=t['source_sha256'],adapter_sha=ev['adapter_sha256'],
                calls=len(calls),last_frame=calls[-1],end_t_s=float(times[-1]),
                reach_contact=first(left|right),reach_bilateral=first(bilateral),
                reach_four=first(np.min(force,axis=1)>=.5),lift_15=first(h>=.15),
                lift_peak_m=float(h.max()),terminal_min_m=float(h[last].min()),terminal_tilt_deg=float(tilts[last].max()),
                bilateral_fraction_last=float(bilateral[last].mean()),finger_fraction_last=float((force[last].min(axis=1)>=.5).mean()),
                harness=bool(t['success']),failure=t.get('failure')or'',true_frames_ending=int(calls[-1]),
                clips=ev['clipped_values'],requested=ev['requested_values'])
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    allrows=rows(RECORDS/'basket_trials.csv')
    placements={x['id']:x for x in read(X/'cases.json')if x['asset']==TARGET}
    audit=[];timing=[];base={};schedules={}
    tags=MODELS+['wb19c_repeat']
    for key in tags:
        batch=[x for x in allrows if x['asset']==TARGET and x['group']==key]
        assert len(batch)==36
        for r in batch:
            folder=Path(r['trial'])
            c=placements[r['id']]
            val=score(folder,c,r['sha256'])
            item=reduce_one(folder,r)
            assert all(str(val[k])==r[k] for k in ['complete_success','strict_3s_hold','truncated','nonhand_collision','stable_no_floor_drop'])
            assert (val['failure']or'')==r['failure'] and val['policy_calls']==int(r['policy_calls'])
            assert item['last_frame']==10*(item['calls']-1)
            assert item['runner_sha']==sha(X/'lite/policy_basket_woven_trial.py')
            assert item['adapter_sha']==sha(X/'lite/xy_policy.py')
            audit.append(dict(skill=key,pose=c['id'],cohort=c['cohort'],complete=int(val['complete_success']),strict=int(val['strict_3s_hold']),truncated=int(val['truncated']),**item))
            if key.startswith('wb19c'):
                base.setdefault(r['id'],[]).append(val['complete_success'])
        print(key,'verified',len(batch),'hold/end',sum(t['complete']for t in audit if t['skill']==key),flush=True)
    table(out/'history.csv',audit)
    # Two additional server archives hold the same weights but a different query schedule.
    # Adjust only the query-count test here. Full-horizon executions have exactly 100 calls.
    for group in ['wb22n','wb22nr1']:
        e=X/'evaluation'/group
        cfg=read(e/'protocol.json')
        assert cfg['execute']==10 and cfg['cut_frame']==400 and cfg['execute_after']==20
        for q in read(e/'summary.json'):
            c=placements[q['id']]
            assert q['duration']==80 and q['plan_sha256']==c['plan_sha256']
            assert q['sha256']==read(RECORDS/'wb_n21ftplan.json')['sha']
            p=Path(q['trial'])
            expected=list(range(0,400,10))+list(range(400,1600,20))
            frames=[z['frame'] for z in read(p/'result.json')['policy_evaluation']['inference_calls']]
            assert expected[:len(frames)]==frames
            use=score(p,c,q['sha256'])
            full=len(frames)==100 and use['failure']in (None,'LIFT_HOLD_CRITERIA_NOT_MET')
            ok=bool(use['stable_no_floor_drop']and full)
            assert ok==q['complete_success'] and use['strict_3s_hold']==q['strict_3s_hold']
            timing.append(dict(skill=group,pose=q['id'],complete=int(ok),strict=int(use['strict_3s_hold']),calls=len(frames),status=use['failure']or''))
            schedules.setdefault(q['id'],[]).append(ok)
        print(group,len(schedules),flush=True)
    assert set(base)==set(schedules)==set(placements)
    table(out/'cadence.csv',timing)
    pair=[]
    for id,seq in base.items():
        assert len(seq)==len(schedules[id])==2
        pair.append(dict(pose=id,regular=int(seq[0]),regular_repeat=int(seq[1]),slow=int(schedules[id][0]),slow_repeat=int(schedules[id][1])))
    table(out/'paired_cadence.csv',pair)
    print('crossed',Counter((sum(v),sum(schedules[k]))for k,v in base.items()),flush=True)
    save(out/'checks.json',dict(traces=len(audit),cadence=len(timing),script=sha(Path(__file__)),raw=sha(RECORDS/'basket_trials.csv')))
if __name__=='__main__':main(Path(sys.argv[1]))
