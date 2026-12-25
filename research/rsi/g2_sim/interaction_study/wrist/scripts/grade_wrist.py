"""Re-grade every archived rollout with locked metrics, control/pose provenance and camera hashes."""
from vcommon import *
from audit_vision import audit
from wrist_diagnostic import extract,Kinematics
import h5py,cv2
P=V/'protocol'
def inspect(folder,kin):
    s=read(folder/'summary.json')
    f=folder/'trials'/s['trial']
    official=read(f/'result.json')
    row=audit(folder,True)
    gap=extract(folder.name,kin)
    method=gap['method'];stage=gap['stage'];tid=gap['task']
    mode=method+'_'+stage
    assert s['vision_mode']==mode
    design=read(P/'layouts.json')
    assert read(folder/'request.json')['study']==sha(P/'layouts.json')
    assert sha(P/(mode+'.json'))==read(P/'sets'/(method+'.json'))['protocols'][mode]
    assert read(P/'sets'/(method+'.json'))['layout']==sha(P/'layouts.json')
    assert row['plan']==design['plan'][stage][tid] and s['launch']==design['episode'] and s['runner']==design['runner']
    assert sha(V/'scripts/score_pinned.py')==s['scorer']==design['scoring']
    assert row['passed']==gap['complete']and row['strict']==gap['strict']and row['terminal']==gap['terminal']
    layout=design['offsets_mm'][stage][tid]
    assert math.hypot(gap['x_mm']-layout[0],gap['y_mm']-layout[1])<10.
    assert row['frames_verified']==row['calls']==row['unique_inputs']
    for k,v in gap.items():
        if k not in row:row[k]=v
    row.update(method=method,direction=stage,requested_x_mm=layout[0],requested_y_mm=layout[1],
           left_outer_error=int(gap['event_link'].startswith('gripper_l_outer_')),
           affected_left_outer=0,any_surface_violation=int(bool(official.get('surface_error_events'))),
           estimated_y_mm=None,wrist_queries=0,wrist_moving=0,final_trim_mm=0.,
           first_move_call=None,last_move_call=None,lock_call=None,first_grip_call=None,final_command_error_mm=None,
           wrist_error_mm=None,held_when_closed=1,moved_after_contact=0,pair_disagreement_mm=None,
           camera_median_ms=None,peak_ik_mm=None,max_trim_step_mm=0.,first_contact_center_mm=None,
           no_feedback_after_freeze=True,trial_duration_s=s['wall_s'],recipe=sha(P/(mode+'.json')),
           camera_log_sha=sha(folder/'vision_trace.jsonl'),first_15cm_s=None)
    row['affected_left_outer']=int(any(z['link'].startswith('gripper_l_outer_')for z in official.get('surface_error_events',[])))
    if row['first_bilateral_s']!='':
        row['first_contact_center_mm']=math.hypot(row['first_bilateral_midpoint_dx_mm'],row['first_bilateral_midpoint_dy_mm'])
    samples=read(f/'samples.json')
    row['first_15cm_s']=next((z['t']for z in samples if z['lift_m']>=.15),None)
    tr=[json.loads(x)for x in (folder/'vision_trace.jsonl').read_text().splitlines()]
    with h5py.File(f/'episode.partial.hdf5','r')as h:
        select=np.flatnonzero(h['rgb_present'][:])
        ts=h['timestamps'][:][select];qs=h['observations/qpos'][:][select]
    closure=np.flatnonzero(qs[:,14:].max(1)>-.72)
    if len(closure):row['first_grip_call']=int(closure[0])
    signals=[]
    if method!='prior':
        r=[x['registration']for x in tr]
        row['peak_ik_mm']=max(x['max_ik_mm'] for x in r)
        row['final_command_error_mm']=r[-1]['sent_mm'][1]-gap['y_mm']
        if 'wrist'in r[-1]:
            moving=[];lat=[];dif=[];frozen=False;trim=0.
            for k,v in enumerate(r):
                a=v['wrist'];obs=a['observation']
                assert abs(a['grip_max']-max(qs[k,14:]))<1.e-5
                assert not frozen or a['frozen']
                if a['frozen']and not frozen:row['lock_call']=k
                frozen|=a['frozen']
                assert not frozen or a['adjustment_mm']==trim
                assert not frozen or not a['used']
                assert not a['used']or a['grip_max']<=-.72
                if a['used']:row['estimated_y_mm']=a['y_median_mm']
                delta=a['adjustment_mm']-trim
                row['max_trim_step_mm']=max(abs(delta),row['max_trim_step_mm'])
                assert abs(delta)<=2.4001 and abs(a['adjustment_mm'])<=14.001
                if abs(delta)>1.e-7:
                    assert not frozen and a['used']and a['height_m']>=.439
                    moving.append(k)
                    if row['first_touch_s']!=''and ts[k]>=row['first_touch_s']:row['moved_after_contact']+=1
                trim=a['adjustment_mm']
                sy=next((x['object_position'][1]for x in samples if x['t']>=ts[k]-.0501),None)
                if obs is not None:
                    lat.append(obs['ms']);dif.append(abs(obs['left']['y']-obs['right']['y']))
                signals.append(dict(job=folder.name,k=k,t_s=ts[k],head_y_mm=a['head_y_mm'],estimated_y_mm=a['y_median_mm'],
                    current_image_y_mm=obs['estimate'][1]if obs else None,true_y_mm=None if sy is None else 1000*sy,
                    midpoint_mm=a['mid_y_mm'],reg_reason=a['reason'],used=a['used'],trim_mm=trim,delta=delta,locked=frozen,
                    grip=a['grip_max'],tcp_height_mm=1000*a['height_m'],aperture_mm=1000*a['width_m'],score=obs['peak']if obs else None,
                    left_mm=obs['left']['y']if obs else None,right_mm=obs['right']['y']if obs else None,
                    left_score=obs['left']['peak']if obs else None,right_score=obs['right']['peak']if obs else None,
                    camera_ms=obs['ms']if obs else None))
            row['wrist_queries']=len(lat);row['wrist_moving']=len(moving);row['final_trim_mm']=trim
            if moving:row.update(first_move_call=moving[0],last_move_call=moving[-1])
            if lat:row.update(pair_disagreement_mm=float(np.median(dif)),camera_median_ms=float(np.median(lat)))
            if row['estimated_y_mm'] is not None:row['wrist_error_mm']=row['estimated_y_mm']-gap['y_mm']
    return row,signals
def run():
    cv2.setNumThreads(1)
    kin=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    for p in sorted((V/'runs').glob('*/audit.json')):
        f=V/'records'/(p.parent.name+'.json');lines=f.with_suffix('.csv')
        if f.exists()and '--refresh'not in sys.argv:continue
        row,signals=inspect(p.parent,kin)
        if f.exists():assert read(f)==row
        else:
            if signals and not lines.exists():table(lines,signals)
            save(f,row)
        print(row['job'],row['passed'],row['strict'],row['failure'],round(row['peak_m']*100,2),
           'trim',round(row['final_trim_mm'],2),'surface',round(row['max_contact_mm'],4),flush=True)
if __name__=='__main__':run()
