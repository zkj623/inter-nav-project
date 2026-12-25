"""Independently rerun the original score and verify image timing, identity, and input hashes."""
from vcommon import *
import cv2,h5py,time,argparse
from score_pinned import score
def frame(h,j):
    views=np.zeros((3,224,224,3),np.uint8)
    for c in range(3):
        a,b=limits[c]
        views[c,a:b]=cv2.resize(h['observations/images/'+cams[c]][j],(224,b-a),interpolation=cv2.INTER_AREA)
    return views
def audit(job,full):
    d=read(job/'summary.json')
    record=read(job/'request.json');task=record['scenario'];mode=d['vision_mode']
    spec=V/'protocol'/(mode+'.json');settings=read(spec)
    assert sha(spec)==d['vision_config_sha'] and d['server']==settings['files'][settings['server']]
    assert all(sha(V/name)==s for name,s in settings['files'].items())
    assert d['sha256']==cksha and d['sim_rc']==0 and d['runner']==settings['runner']
    assert d['episode']['plan_sha256']==sha(job/'init/basket_woven.json')
    sf=R/room(task)
    assert record['protocol']==sha(sf/'meta.json')
    meta=read(sf/'meta.json')
    reference=R/raw_task(task)
    if not settings['params'].get('probe'):
        assert d['episode']['plan_sha256']==sha(reference/'init/basket_woven.json')
    trial=job/'trials'/d['trial'];summary=read(trial/'result.json')
    t=summary['policy_evaluation']
    assert t['sha256']==cksha and t['chunk']==50 and t['execute_steps']==10
    assert summary['source_sha256']==d['runner'] and summary['room_condition']['stage']==meta['prepared']
    assert summary['robot_fixed_to_world'] and not summary['object_attachment']
    assert abs(summary['anchor_m']-.0404)<1.e-7
    assert not summary.get('light_diagnostic')
    measured=score(trial,d['episode'],cksha)
    assert all(d[k]==v for k,v in measured.items())
    trace=[] if mode=='raw' else [json.loads(x)for x in (job/'vision_trace.jsonl').read_text().splitlines()]
    if mode!='raw':assert len(trace)==d['policy_calls'] and t['vision_recipe']==sha(spec)
    head=[];checked=0;diff=[]
    with h5py.File(trial/'episode.partial.hdf5','r')as h:
        keys=np.flatnonzero(h['rgb_present'][:])
        assert np.array_equal(keys,np.arange(len(keys))*10)
        assert np.array_equal(keys,[x['frame']for x in t['inference_calls']])
        assert len(keys)==d['policy_calls']
        ts=h['timestamps'][:]
        assert np.allclose(np.diff(ts),.05,atol=.00002)
        assert np.isfinite(h['action'][:]).all()
        for cam in cams:
            delta=np.abs(h['image_timestamps/'+cam][:][keys]-ts[keys])
            assert delta.max()<1/120+.0002
            diff.append(delta.max())
        if d['complete_success']:assert len(keys)==160 and len(ts)==1600
        for ii in range(len(keys)):
            if not full and ii not in (0,len(keys)//2,len(keys)-1):continue
            im=frame(h,keys[ii]);head.append(float(im[0,42:182].mean()))
            if trace:
                obs=h['observations/qpos'][keys[ii]]
                assert hashlib.sha256(im.tobytes()).hexdigest()==trace[ii]['rgb'],('rgb',ii)
                assert hashlib.sha256(obs.astype('f').tobytes()).hexdigest()==trace[ii]['q'],('q',ii)
            checked+=1
        steps=len(ts)
    ncall=d['policy_calls'];ok=bool(d['complete_success'] and not summary['room_extra'])
    assert ok==read(job/'audit.json')['passed']
    return dict(job=job.name,task=task,mode=mode,complete=int(d['complete_success']),strict=int(ok and d['strict_3s_hold']),
                terminal=int(d['harness_success']),passed=int(ok),peak_m=d['max_lift_m'],hold_min=summary.get('min_hold_lift_m'),
                hold_four_fraction=summary.get('hold_four_finger_contact_fraction'),extra_points=summary['room_extra'],
                nonhand=int(d['nonhand_collision']),truncated=int(d['truncated']),failure=d.get('failure')or'',
                calls=ncall,steps=steps,unique_inputs=len({r['rgb']for r in trace}) if trace else None,
                unique_outputs=len({r['chunk']for r in trace}) if trace else None,
                frames_verified=checked if trace else None,max_skew_ms=1000.*max(diff),mean_head=head[0],
                inference_ms=1000.*np.median([z['wall_s']for z in t['inference_calls']]),gpu=d['gpu'],
                plan=d['episode']['plan_sha256'],scene=meta['prepared'],result_sha=sha(trial/'result.json'),score_sha=sha(job/'summary.json'))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('job')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    for name in a.job.split(','):
        rec=audit(V/'runs'/name,a.full)
        print(name,rec['passed'],rec['strict'],rec['calls'],rec['peak_m'],rec['failure'],rec['frames_verified'],flush=True)
        if a.full:save(V/'eval'/(name+'.json'),rec)
if __name__=='__main__':main()
