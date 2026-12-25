"""Post hoc diagnostic based only on the sensor, force and pose records.
No controller imports this module, and no model parameters are selected with these data.
"""
from vcommon import *
from collections import Counter
import math
sys.path.insert(0,str(TR))
from g2_kinematics import Kinematics
A=V
def extract(job,kin):
    f=V/'runs'/job
    rec=read(f/'summary.json');trial=f/'trials'/rec['trial']
    r=read(trial/'result.json');states=read(trial/'samples.json')
    row=read(f/'audit.json');t=row['task'];mode=row['mode']
    base=read(R/raw_task(t)/'init/basket_woven.json')['plans'][0]
    assert not r['object_attachment'] and r['robot_fixed_to_world']
    posed=np.array(r['settled_room_target'][:2])
    planned=np.array(base['object_position'][:2])
    observed=1000*(posed-planned)
    trace=[json.loads(x)for x in (f/'vision_trace.jsonl').read_text().splitlines()]
    registration=trace[-1].get('registration')
    hasreg=mode.rsplit('_',1)[0]!='prior'
    assert hasreg==bool(registration)
    out=dict(task=t,job=job,stage=mode[-1],
          method=mode.rsplit('_',1)[0],mode=mode,complete=int(row['passed']),strict=int(row['strict']),
          terminal=int(rec['harness_success']),reason=rec['failure']or'',
          x_mm=observed[0],y_mm=observed[1],estimate_x_mm='',estimate_y_mm='',signed_error_x_mm='',signed_error_y_mm='',
          radial_error_mm='',selected_dx_mm=0.,selected_dy_mm=0.,pose_lock_count='',
          first_touch_s='',first_bilateral_s='',first_bilateral_midpoint_dx_mm='',first_bilateral_midpoint_dy_mm='',
          first_bilateral_object_dx_mm='',first_bilateral_object_dy_mm='',first_four_s='',
          four_samples=0,force_peak_N=0.,approximate_fk_max_base_tilt_deg=max(v['base_tilt_deg']for v in states),
          event_link='',error_time_s='',max_contact_mm=1000*r['max_contact_surface_error_m'],distance_limit_mm=1000*r['max_contact_point_surface_error_m'],
          final_lift_mm=1000*states[-1]['lift_m'],peak_lift_mm=1000*rec['max_lift_m'],result_sha=sha(trial/'result.json'))
    assert out['result_sha']==row['code'] and out['distance_limit_mm']==2.5
    if hasreg:
        est=np.array(registration['estimate_mm'])
        chosen=registration['residual_mm'];err=est-observed
        out.update(estimate_x_mm=est[0],estimate_y_mm=est[1],signed_error_x_mm=err[0],signed_error_y_mm=err[1],
            radial_error_mm=np.linalg.norm(err),selected_dx_mm=chosen[0],selected_dy_mm=chosen[1],pose_lock_count=registration['observations'])
    for a in states:
        forces=[sum(v for j,v in a['finger_forces'].items()if j.startswith('gripper_'+k+'_'))for k in ('l_inner','l_outer','r_inner','r_outer')]
        out['force_peak_N']=max(out['force_peak_N'],sum(forces))
        if max(forces)>=.5 and out['first_touch_s']=='':out['first_touch_s']=a['t']
        if min(forces)>=.5:
            if out['first_four_s']=='':out['first_four_s']=a['t']
            out['four_samples']+=1
        if max(forces[:2])<.5 or max(forces[2:])<.5 or out['first_bilateral_s']!='':continue
        out['first_bilateral_s']=a['t']
        # Diagnostic only. The torso is effectively fixed. Account for measured base translation.
        tf=np.eye(4);tf[:3,3]=a['base_position']
        poses=kin.fk(a['joint_positions'],tf)
        tcp=[(poses['arm_'+k+'_end_link']@np.asarray(base['tcp']))[:2,3]for k in ('l','r')]
        center=np.mean(tcp,axis=0)
        obj=np.array(a['object_position'][:2]);diff=1000*(center-obj);moved=1000*(obj-posed)
        out.update(first_bilateral_midpoint_dx_mm=diff[0],first_bilateral_midpoint_dy_mm=diff[1],
              first_bilateral_object_dx_mm=moved[0],first_bilateral_object_dy_mm=moved[1])
    errors=r.get('surface_error_events',[])
    if errors:out.update(event_link=errors[0]['link'],error_time_s=errors[0]['t'])
    print(t,out['stage'],out['method'],'y/estimate',round(observed[1],2),
          round(float(out['estimate_y_mm']or 0),2),'midpoint',*[round(float(out['first_bilateral_midpoint_d'+c+'_mm']or 0),2)for c in 'xy'],
          'contact mm',round(out['max_contact_mm'],3),out['event_link'],'strict',out['strict'],flush=True)
    return out
