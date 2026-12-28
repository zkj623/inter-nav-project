"""Audit a sealed basket trial. Separate simulation criteria from URDF feasibility.
Read the release annotations only after the observed trajectory has ended.
"""
import sys,math,gzip,hashlib,json,os
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
from scipy.spatial.transform import Rotation
from pose_eval import write_csv
from wrist_bound import GravityCompensation
ROOT=Path(os.environ['ROOT'])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(loc,dst,rt,manifest):
    from v1_release import R,MODEL
    from binding import source_dir,check_bundle
    run=loc.parent
    assert __debug__ and run.parent==ROOT/'agents/vision/runs' and (run/'result.json').is_file()
    dst.mkdir()
    state=read(loc/'samples.json');result=read(loc/'result.json');q=read(loc/'plan.json')
    events=read(loc/'events.json');drives=read(loc/'drives.json')
    task=read(loc/'task.json');tag=loc.name
    i_stage=result['index'];offset=result['start_step']
    assert tag=='step%d'%i_stage and offset%6==0 and result['step']>=offset
    if not state:
        print(tag,'no measurements',flush=True);return
    checks={};touch=defaultdict(set);support=Counter();counts=Counter();bad=[];trace=[];pad=defaultdict(float)
    target='/World/Objects/'+result['instrumented_actor']
    positive=[];digits=Counter()
    phasepoints=Counter();seen=Counter();perstep=defaultdict(float);rolling=defaultdict(list)
    with gzip.open(loc/'contact_points.jsonl.gz','rt') as stream:
        for line in stream:
            step,phase,a,b,xyz,n,v=json.loads(line)
            ns=float(np.linalg.norm(v))
            assert ns>.001 and offset<=step<=result['step'] and np.isfinite([ns,*xyz,*n]).all()
            check_wheel='wheel' in a and a.endswith('_link2') and b.startswith('/World/Environment/') and abs(n[2])>.70 and xyz[2]<.08
            hand=b.startswith(target) and a.startswith('/robot/gripper_') and a.endswith('_link4')
            if check_wheel:
                counts['wheel']+=1;support['/'.join(b.split('/')[4:6])]+=1
                if not (abs(n[2])>.9 and abs(xyz[2])<.05):counts['strict_wheel_extra']+=1;seen[phase]+=1
            elif hand:
                side=a.split('gripper_')[1][0]
                assert side in 'lr'
                counts['finger']+=1;touch[step].add(side);digits[a]+=1;pad[step,a]+=ns;positive.append(step)
                phasepoints[phase]+=1;perstep[step,side]+=ns;rolling[phase].append(step)
                trace.append(dict(step=step,time_s=step/120,phase=phase,link=a,actor=b,x=xyz[0],y=xyz[1],z=xyz[2],impulse_Ns=ns))
            else:
                counts['other']+=1
                if len(bad)<7:bad.append([step,phase,a,b,xyz,ns])
    with np.load(loc/'joint_history.npz') as d:
        names=list(d['dof_names']);base=d['base_xyz_wxyz'];obj=d['object_xyz_wxyz'];measured=d['joint'];command=d['command']
        checks['samples']=bool(len(state)==len(d['time_s']) and np.allclose(d['time_s'],offset/120+np.arange(1,len(state)+1)/20) and all(r['step']==offset+6*(j+1) for j,r in enumerate(state)) and all(np.isfinite(a).all() for a in (measured,command,base,obj)))
        checks['aligned']=bool(np.allclose(base[:,:3],[r['base'] for r in state]) and np.allclose(obj[:,:3],[r['object'] for r in state]))
        checks['stage_clock']=bool(state[-1]['step']==result['step'] and all(abs(r['t']-r['step']/120)<1.e-7 for r in state))
        ids=list(d['actor_names']);poses=d['all_xyz_wxyz']
        assert ids==['O01','O02','O03'] and ids==sorted([result['instrumented_actor']]+result['other_actors'])
        assert poses.shape==(len(state),3,7) and np.isfinite(poses).all()
        checks['actors_aligned']=np.allclose(poses[:,ids.index(result['instrumented_actor'])],obj) and np.allclose(poses[:,[ids.index(a) for a in result['other_actors']],:3],[t['others'] for t in state])
        checks['continuous_base']=bool(np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1).max(initial=0)<.025)
    settling=[i for i,t in enumerate(state) if t['phase']=='settle']
    if not settling:settling=[0]
    i=settling[-1];start=obj[i,:2];z0=obj[i,2];peak=np.max(obj[:,2]-z0)
    phase_order='settle initial_route turn navigate_to_bay unfold approach dock verify_target lean lower pinch lift hold carry lower_load release raise_hands stand_upright verify_release withdraw to_fold_bay fold exit rest done'.split()
    reached=[e['phase'] for e in events];rest=[r for r in state if r['phase']=='rest']
    hold=[r for r in state if r['phase']=='hold'][-60:]
    carry=[r for r in state if r['phase']=='carry']
    others=np.asarray([t['others']for t in state[i:]])[:,:,:2];other=np.linalg.norm(others-others[0],axis=-1).max()
    both=sum(len(z)==2 for z in touch.values())
    def bilateral(state):
        return all(any(t.startswith('gripper_'+s+'_')for t in state['fingers'])for s in 'lr')
    def measure_phase(z):
        if not z:return dict(frames=0,both=0,both_ratio=0.,min_lift_m=None,both_steps=0,min_both_ns=None,max_missing_s=None)
        hit=sum(bilateral(t)for t in z)
        a=z[0]['step']-6;b=z[-1]['step']
        joint=[t for t in range(a,b)if len(touch.get(t,[]))==2]
        return dict(frames=len(z),both=hit,both_ratio=hit/len(z),min_lift_m=min(r['object'][2]-z0 for r in z),both_steps=len(joint),min_both_ns=min((min(perstep[t,c]for c in 'lr')for t in joint),default=None),max_missing_s=(max(np.diff([a-1]+joint+[b]))-1)/120)
    ready=measure_phase(hold);loaded=measure_phase(carry)
    begin=np.array(q['start']);goal=np.array(q['goal']);heading=q['yaw_rad']
    scene_start=np.array(task['start_position_m'][:2]);scene_goal=np.array(task['goal_position_m'][:2])
    def wrap(x):return abs((x+180.)%360.-180.)
    angles=np.unwrap([z['object_yaw']for z in state]);yaw=np.degrees(angles-angles[i]);peak_tilt=max(t['object_tilt']for t in state)
    final_obj=np.linalg.norm(obj[-1,:2]-q['landing']);final_base=np.linalg.norm(base[-1,:2]-goal)
    g=GravityCompensation();cap={j['name']:j['effort']for j in g.js}
    urdf=all(0<drives[name][2]<=v+1.e-6 for name,v in cap.items())
    except_torso=all(0<drives[name][2]<=v+1.e-6 for name,v in cap.items() if 'body_joint' not in name)
    ratios=[];torso=[];arm=[]
    for p,z in zip(base,measured):
        t=np.eye(4);t[:3,:3]=Rotation.from_quat(np.roll(p[3:],-1)).as_matrix();t[:3,3]=p[:3]
        values=dict(zip(names,z));tau=g.torques(values,t);ratios.append(max(abs(v)/cap[u]for u,v in tau.items()))
        torso.append(max(abs(v) for u,v in tau.items() if 'body_joint'in u))
        arm.append(max(abs(v)/cap[u] for u,v in tau.items()if 'arm_'in u))
    checks.update(timeline=reached==phase_order,original_start=np.linalg.norm(base[0,:2]-begin)<.015 and wrap(math.degrees(heading-state[0]['yaw']))<1.2,simulation_profile=except_torso and ((urdf and result['profile']=='urdf') or (not urdf and result['profile']=='ideal_torso')),physical_object=result['mass_kg']==1. and result['solver_position_velocity_iterations']==[32,8],unwanted_absent=counts['other']==0,strict_support=counts['strict_wheel_extra']==0 and counts['wheel']>0,contact_alarm_absent=max(pad.values(),default=0.)<=1 and 'event' not in result['pad_guard'],intended_phases=bool(phasepoints)and set(phasepoints).issubset({'lower','pinch','lift','hold','carry','lower_load','release','raise_hands'}),bilateral_pinch=result.get('pinch_frames',0)>=5 and both>=120,hold_3s=ready['frames']==60 and ready['both']>=30 and ready['min_lift_m']>=.15,controlled_carry=loaded['frames']>=20 and loaded['both_ratio']>=.5 and loaded['min_lift_m']>=.13,release=bool(rest and not any(t['fingers']for t in rest)and not any(p in phasepoints for p in ['stand_upright','withdraw','exit','fold','rest'])),placement=final_obj<.07 and abs(obj[-1,2]-z0)<.015 and abs(yaw[-1])<12.,stable=peak_tilt<=18 and len(rest)>=30 and max(t['object_tilt'] for t in rest[-20:])<4. and np.max(np.linalg.norm(obj[-20:,:2]-obj[-1,:2],axis=1))<.005,no_other_shift=other<.015,base_stop=final_base<.055 and len(rest)>=30 and all(t['speed']<.025 and t['angular']<.05 for t in rest[-20:]),continuous_load=np.max(np.linalg.norm(np.diff(obj[:,:3],axis=0),axis=1),initial=0.)<.03)
    stats=dict(sim_s=result['physics_seconds'],steps=len(state),physics_steps=result['step'],net_m=float(np.linalg.norm(obj[-1,:2]-start)),lift_m=peak,hold=ready,carry=loaded,max_tilt=peak_tilt,net_z_m=obj[-1,2]-z0,yaw_change_deg=yaw[-1],max_abs_yaw_deg=max(abs(yaw)),other_max_m=other,peak_impulse_per_pad_Ns=max(pad.values(),default=0.),contact_points=counts,support_pairs=support,extra_by_phase=seen,both_steps=both,either_steps=len(touch),links=digits,finger_by_phase=phasepoints,first_step=min(positive,default=None),last_step=max(positive,default=None),peak_static_fraction=max(ratios),peak_arm_fraction=max(arm),peak_torso_Nm=max(torso),urdf_caps=urdf,base_final_error_m=final_base,base_path_m=np.sum(np.linalg.norm(np.diff(base[:,:2],axis=0),axis=1)),placement_error_m=final_obj,max_body_error_rad=max(x['body_error_rad'] for x in state),max_arm_error_rad=max(x['arm_error_rad']for x in state),max_base_tilt=max(t['base_tilt'] for t in state))
    from bk_source import B,C,V
    from v1_release import emit
    import planner
    episode=V/q['scene']/'episodes.json';assert sha(episode)==read(B/'g2_navigation/v1-test-inputs.json')[q['scene']]['episodes.json']
    meta=read(episode)
    assert q['release']==C and q['task']==result['task']==task['id']
    task_ref=next(r for r in meta['tasks']if r['id']==task['id'])
    assert all(task[k]==task_ref[k] for k in ['id','start_position_m','start_yaw_rad','goal_position_m'])
    ref=next(r for r in meta['objects']if r['instance_id']==result['instrumented_actor'])
    stats['marker_error_m']=math.dist(obj[-1,:2],ref['parking_position_m'][:2])
    stats['initial_xy_error_mm']=math.dist(start,q['expected_xy'])*1000
    stats['initial_yaw_error_deg']=wrap(q['object_yaw_deg']-np.degrees(angles[i]))
    reference_xy=ref['position_m'][:2]
    if manifest['plan'].startswith('split/') and i_stage==len(manifest['keys'])-1:
        prev=run/('step%d'%(i_stage-1))
        previous=read(prev/'result.json')
        assert previous['instrumented_actor']==result['instrumented_actor'] and previous['track']==result['track']
        assert previous['complete'] and previous['step']==offset
        with np.load(prev/'joint_history.npz') as old:
            reference_xy=old['object_xyz_wxyz'][-1,:2]
        observation=read(prev/'post_scan.json')
        assert observation['accepted'] and np.allclose(q['expected_xy'],observation['estimate']['xy'])
        checks['release_to_regrasp']=math.dist(start,reference_xy)<.015
    checks['initial_detection']=stats['initial_xy_error_mm']<15 and min(stats['initial_yaw_error_deg'],180.-stats['initial_yaw_error_deg'])<5. and math.dist(start,reference_xy)<.02
    items0=[];items1=[]
    for m in meta['objects']:
        name=m['instance_id'];p=m['position_m'][:2];h=m['yaw_deg']
        items0.append(planner.Instance(name,m['asset_id'],p,h,p))
        actual=poses[-1,ids.index(name)]
        p=actual[:2];h=Rotation.from_quat(np.roll(actual[3:],-1)).as_euler('xyz',degrees=True)[2]
        items1.append(planner.Instance(name,m['asset_id'],p,h,p))
    planner.R=.03;planner.kernels.cache_clear()
    with np.load(R/'release01/inputs'/(q['scene']+'.npz'))as f:
        first,last=(planner.Scene(f,seq,MODEL/'object_assets') for seq in (items0,items1))
    s=first.cell(begin);t=first.cell(goal)
    checks['initially_blocked']=not first.connects([],first.cell(scene_start),first.cell(scene_goal))
    checks['handoff_connected']=last.connects([],s,t)
    with np.load(loc/'layers.npz')as f:fields={k:f[k]for k in f}
    from bk_staged import setup,K,stamp
    setup()
    post=stamp(fields['stowed'],K(q['asset'],math.degrees(angles[-1]),fields['rest'],True),fields['origin'],obj[-1,:2])
    # Validate the recorded base path against the phase-specific footprint
    # mask at measured points and between them. Post map uses actual final pose.
    def projected(seq,layer):
        if not seq:return False
        x=np.array(seq)
        if len(x)>1:x=np.linspace(x[:-1],x[1:],5).reshape(-1,2)
        v=np.rint((x-first.origin)/planner.R).astype(int)
        return np.all(v>=0) and np.all(v<np.array(layer.shape[::-1])) and np.all(layer[v[:,1],v[:,0]])
    for name,ph,mapkey in [('entry',('settle','initial_route'),'first'),('turn',('turn',),'turn'),('bay',('navigate_to_bay',),'ingress'),('open',('approach',),'approach'),('dock',('dock',),'opened'),('arm',('lean','lower','pinch','lift','lower_load','release','raise_hands','stand_upright'),'arc'),('carry',('carry',),'carry'),('retreat',('withdraw',),'opened'),('exit',('exit','rest'),None)]:
        if name=='exit' and 'exit_heading_deg' in q:
            checks['path_exit']=False
            if 'pivot' not in result:continue
            proof=result['pivot']
            u,v=proof['start_step'],proof['finish_step']
            assert u<v and u%6==v%6==0 and proof['goal_deg']==q['exit_heading_deg']
            d=read(loc/'replan.json')
            assert d['exit_heading_deg']==q['exit_heading_deg']
            goal_heading=q['exit_heading_deg']
            pivot=d['pivot']
            # Audit the entire 2.5 degree sampled rotation sweep. Include
            # phase-boundary samples in both adjacent swept-footprint checks.
            from bk_staged import head,rotate
            from binding import seed
            bank=seed(q['seed_name'],q['orientation']=='opposite_hypothesis')['bank']
            hd=q['base_yaw_deg'];delta=head(goal_heading-hd)
            envelope=rotate(bank['rest'],hd)
            for ang in np.linspace(hd,hd+delta,1+max(2,math.ceil(abs(delta)/2.5))):
                envelope|=rotate(bank['rest'],ang)
            st=rotate(bank['rest'],goal_heading);envelope|=st
            assert np.array_equal(st,fields['post_rest']) and np.array_equal(envelope,fields['post_sweep'])
            post_turn=stamp(fields['post_turn'],K(q['asset'],math.degrees(angles[-1]),envelope,True),fields['origin'],obj[-1,:2])
            final_map=stamp(fields['post_room'],K(q['asset'],math.degrees(angles[-1]),st,True),fields['origin'],obj[-1,:2])
            seq=[t for t in state if t['phase'] in ph]
            before=[t['base'][:2] for t in seq if t['step']<=u]
            turning=[t for t in seq if u<=t['step']<=v]
            after=[t['base'][:2] for t in seq if t['step']>=v]
            checks['path_exit']=projected(before,post) and projected(after,final_map)
            checks['pivot_sweep']=projected([t['base'][:2]for t in turning],post_turn)
            checks['pivot_pose']=len(turning)==(v-u)//6+1 and all(math.dist(t['base'][:2],pivot)<.015 for t in turning) and wrap(math.degrees(turning[0]['yaw'])-hd)<1.2 and wrap(math.degrees(turning[-1]['yaw'])-goal_heading)<1.2
            checks['pivot_route']=projected(d['after_turn']['path'],final_map)
            continue
        seq=[t['base'][:2]for t in state if t['phase'] in ph]
        checks['path_'+name]=projected(seq,fields[mapkey] if mapkey else post)
    if (loc/'replan.json').is_file():
        d=read(loc/'replan.json');checks['new_exit']=d['found'] and projected(d['exit']['path'],post)
    else:checks['new_exit']=False
    from bk_local2 import estimate
    for m in ['bk_local2','chair_track','perception']:
        assert sha(run/(m+'.py'))==sha(ROOT/'scripts/family1'/(m+'.py'))
    for where,prior,xy,h in [('pre_scan',q['expected_xy'],start,angles[i]),('post_scan',q['landing'],obj[-1,:2],angles[-1])]:
        checks[where]=False
        file=loc/(where+'.json')
        if file.is_file():
            saved=read(file)
            retraced=estimate(sorted((loc/where).glob('*.npz')),np.array(prior),q['asset'],q['object_yaw_deg'],'verify'if where=='pre_scan'else 'released')
            if saved['accepted'] and retraced['accepted']:
                a=retraced['estimate'];assert math.dist(a['xy'],saved['estimate']['xy'])<1.e-5 and abs(a['yaw']-saved['estimate']['yaw'])<1.e-3
                err=wrap(a['yaw']-np.degrees(h))
                sym=min(err,180.-err);mm=math.dist(xy,a['xy'])*1000.
                stats[where]=dict(error_mm=mm,yaw_deg=err,axis_deg=sym)
                checks[where]=mm<20. and sym<5.
    src=(run/'controller.py').read_text()
    checks['no_pose_override']=all(t not in src for t in ['obj.set_world_pose','robot.set_world_pose','MakeMatrixXform','set_kinematic_enabled','obj.set_linear_velocity']) and src.count('world.reset(')==src.count('robot.set_joint_positions(')==1
    bundle=source_dir(run,i_stage)
    expected,meta_stage=check_bundle(bundle,rt,i_stage)
    bound=read(loc/'bound.json')
    assert bound['summary']==sha(bundle/'summary.json')
    assert bound['index']==i_stage and bound['key']==q['key']==manifest['keys'][i_stage]
    if i_stage:assert bound['completed']==sha(bundle/'completed.json')
    checks['binding']=expected==q and result['source_plan']==manifest['plan'] and bound['plan']==sha(bundle/('stage%d'%i_stage)/'plan.json')==sha(loc/'plan.json') and sha(loc/'layers.npz')==q['grid'] and sha(loc/'motion.json')==q['motion']and sha(R/q['source'])==q['estimate']and not q['physical_execution_authorized']
    checks['stop_state']=result['complete'] and not result.get('error') and not result.get('stop_reason')
    checks={k:bool(v)for k,v in checks.items()}
    assert not result['physical_execution_authorized']
    hashes={str(p.relative_to(loc)):sha(p)for p in loc.rglob('*') if p.is_file()and p.suffix in ('.json','.npz','.gz','.py','.sha256')}
    record=dict(code=sha(Path(__file__)),physical_execution_authorized=False,passed=all(checks.values()),urdf_success=bool(all(checks.values()) and urdf),profile=result['profile'],task=task['id'],source=tag,track=q['key'],actor=result['instrumented_actor'],commit=C,checks=checks,stats=stats,unclassified=bad,hashes=hashes,stop_reason=result.get('stop_reason'),last_phase=result.get('last_phase'),scope='Simulation audit with a local measured basket, unassigned placement and original navigation goal. Effort relaxation reported separately and never counted as a URDF pass. Peak gravity is a static model diagnostic, excluding load. Reports full >0.001 Ns contact points, strict wheel filter, original and final connectedness and sampled traces against reserved maps. Contact and base state from simulation. No hardware approval or benchmark score.')
    (dst/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False,default=lambda v:v.item()))
    # Raw compressed impulses are retained in the stage directory.
    print(tag,record['passed'],sum(checks.values()),len(checks),[n for n,w in checks.items() if not w],flush=True)
    return record

