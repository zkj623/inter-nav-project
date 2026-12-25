import json, math

def score(T,c,cksha):
    result={}
    is_b=False
    d=json.loads((T/'result.json').read_text()); meta=d.get('policy_evaluation') or {}
    assert meta.get('sha256')==cksha and meta.get('inference_calls'),'missing model identity or inference'
    if d.get('failure')=='HARNESS_ERROR':raise RuntimeError(str(d.get('error')))
    result.update(harness_success=d.get('success'),failure=d.get('failure'),max_lift_m=d.get('max_lift_m'),policy_calls=len(meta['inference_calls']))
    if is_b:
     dense=json.loads((T/'distal_force_120hz.json').read_text())
     period=1/120
    else:
     ss=json.loads((T/'samples.json').read_text())
     dense=[[s['t'],s['lift_m'],s['tilt_deg'],*[sum(float(v) for n,v in s['finger_forces'].items() if n.startswith('gripper_'+k+'_')) for k in ('l_inner','l_outer','r_inner','r_outer')],*s['object_relative_tcp']] for s in ss]
     period=.1
    assert dense,'No physics samples'
    threshold=1. if is_b else .5
    needed=round(3./period); holds=[]
    for force in (False,True):
     count=0; ref=None; end=None;prev=None
     for t,h,tilt,*rest in dense:
      fs=rest[:4];pos=rest[4:]
      if h>=.15 and tilt<=20 and (not force or min(fs)>=threshold):
       if ref is None or (prev is not None and t-prev>period*1.6) or math.dist(ref,pos)>.02:count=0;ref=pos
       count+=1
       if count>=needed and end is None:end=t
      else:count=0;ref=None
      prev=t
     holds.append(end)
    contacts=json.loads((T/'nonhand_contacts.json').read_text()); unsafe=any(x['impulse']>.001 for x in contacts)
    peak=0; drop=None;post_hold_lost=None
    for row in dense:
     t,h,tilt,*rest=row;fs=rest[:4];peak=max(peak,h)
     if peak>=.03 and h<=.005 and max(fs)<1:drop=row[:7];break
     if holds[0] is not None and t>holds[0] and (h<.13 or tilt>20) and post_hold_lost is None:post_hold_lost=row[:7]
    result.update(physics_period_s=period,force_threshold_n=threshold,kinematic_3s_hold=holds[0] is not None and not unsafe,strict_3s_hold=holds[1] is not None and not unsafe,stable_no_floor_drop=holds[0] is not None and not unsafe and drop is None and post_hold_lost is None,nonhand_collision=unsafe,first_hold_end_s=holds[0],possible_floor_drop=drop,post_hold_lost=post_hold_lost)
    result['truncated']=result['policy_calls']<round(c['duration']*2) or d.get('failure') not in (None,'LIFT_HOLD_CRITERIA_NOT_MET')
    result['complete_success']=result['stable_no_floor_drop'] and not result['truncated']
    return result
