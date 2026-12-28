"""Audit the whole continuous episode after shutdown, independently of planning."""
from pathlib import Path
import sys,math,json,traceback
import numpy as np
from scipy.spatial.transform import Rotation
from binding import read,sha,emit,R,ROOT,RUNS,MULTI,MODEL
from stage_audit import verify as audit_one

def checksums(f,roots):
    rows=f.read_text().splitlines()
    assert len(rows)>0
    paths=set()
    for row in rows:
        expected,name=row.split('  ',1)
        path=Path(name).resolve()
        assert any(path.is_relative_to(root) for root in roots)
        assert path.is_file() and sha(path)==expected,name
        paths.add(path)
    return paths

def scene_checks(run,rt,m,task,steps):
    # Release annotations are read only here, after the end of the trial.
    import planner
    from bk_source import B,C,V
    episode=V/task['scene']/'episodes.json'
    assert sha(episode)==read(B/'g2_navigation/v1-test-inputs.json')[task['scene']]['episodes.json']
    meta=read(episode)
    ref=next(v for v in meta['tasks'] if v['id']==task['id'])
    assert all(task[k]==ref[k] for k in ['id','start_position_m','start_yaw_rad','goal_position_m'])
    assert task['id']==m['task'] and task['scene']==task['id'][:3]
    assert task==read(rt/'task.json')
    start=task['start_position_m'][:2];goal=task['goal_position_m'][:2]
    checks={};stats={}
    base=[];allposes=[];times=[];actor=[];stage_end={}
    for j,step in enumerate(steps):
        d=run/('step%d'%j)
        p=read(d/'plan.json')
        assert p['task']==task['id'] and p['release']==C
        assert read(d/'task.json')==task
        assert sha(d/'drives.json')==sha(run/'step0/drives.json')
        result=read(d/'result.json')
        assert result['profile']==m['profile']
        assert result['index']==j and step['step']==result['step']
        assert result['complete']==step['complete'] and result['track']==step['track']==p['key']==m['keys'][j]
        assert result['instrumented_actor']==step['actor']
        actor.append(step['actor'])
        with np.load(d/'joint_history.npz') as f:
            ids=list(f['actor_names'])
            assert ids==['O01','O02','O03']
            b=f['base_xyz_wxyz'];a=f['all_xyz_wxyz'];t=f['time_s']
            assert len(b)==len(t)==len(a) and np.isfinite(a).all() and np.isfinite(b).all()
        bp=b[-1]
        heading=Rotation.from_quat(np.roll(bp[3:],-1)).as_euler('xyz')[2]
        assert math.dist(bp[:2],p['goal'])<.055
        hand=read(d/'handoff.json')
        assert hand['step_index']==j and hand['result']['observations']==j+1
        assert hand['result']['status']==('connected' if j==len(steps)-1 else 'replanned')
        assert math.dist(bp[:2],hand['xy'])<1.e-5 and abs(math.remainder(heading-hand['yaw_rad'],2*math.pi))<1.e-5
        if j==0:
            assert step['start_step']==0 and np.allclose(p['start'],start)
            assert abs(math.remainder(p['yaw_rad']-task['start_yaw_rad'],2*math.pi))<1.e-5
        else:
            assert result['start_step']==step['start_step']==steps[j-1]['step']
            assert np.allclose(p['start'],prev_hand['xy']) and abs(math.remainder(p['yaw_rad']-prev_hand['yaw_rad'],2*math.pi))<1.e-5
            records=read(run/('update%d'%j)/'completed.json')
            assert len(records)==j
            for n,z in enumerate(records):
                prev=run/('step%d'%n)
                assert z['post']==read(prev/'post_scan.json') and z['plan']==sha(prev/'plan.json')
                assert z['post']['accepted'] and z['key']==m['keys'][n]
                assert np.allclose(z['base_xy'],read(prev/'handoff.json')['xy'])
        stage_end[step['actor']]=step['step']//6-1
        prev_hand=hand
        base.append(b);times.append(t);allposes.append(a)
    assert np.allclose(p['goal'],goal)
    base=np.concatenate(base);allposes=np.concatenate(allposes);times=np.concatenate(times)
    checks['absolute_timeline']=np.allclose(times,np.arange(1,len(times)+1)/20.) and steps[-1]['step']==len(times)*6
    checks['base_continuity']=np.linalg.norm(np.diff(base[:,:2],axis=0),axis=-1).max()<.025
    checks['actor_continuity']=np.linalg.norm(np.diff(allposes[:,:,:3],axis=0),axis=-1).max()<.03
    extra=m['plan'].startswith('split/')
    expected=actor[:-1] if extra else actor
    checks['distinct_objects']=len(set(expected))==len(expected)==len(set(m['keys'])) and set(actor)<=set(ids)
    if extra:checks['same_actor_regrasp']=actor[-2]==actor[-1] and m['keys'][-2]==m['keys'][-1]
    checks['original_start']=math.dist(base[0,:2],start)<.015 and abs(math.remainder(Rotation.from_quat(np.roll(base[0,3:],-1)).as_euler('xyz')[2]-task['start_yaw_rad'],2*math.pi))<math.radians(1.2)
    checks['original_goal']=math.dist(base[-1,:2],goal)<.055
    stats['goal_error_m']=math.dist(base[-1,:2],goal)
    stats['distance_m']=float(np.linalg.norm(np.diff(base[:,:2],axis=0),axis=-1).sum())
    stats['actors']=actor;stats['placement']={}
    items0=[];items1=[]
    for obj in meta['objects']:
        name=obj['instance_id'];seq=allposes[:,ids.index(name)]
        pos=obj['position_m'][:2];yaw=obj['yaw_deg']
        rot=Rotation.from_quat(np.roll(seq[:,3:],-1,axis=1))
        angles=np.unwrap(rot.as_euler('xyz')[:,2]);final=np.degrees(angles[-1])
        items0.append(planner.Instance(name,obj['asset_id'],pos,yaw,pos))
        items1.append(planner.Instance(name,obj['asset_id'],seq[-1,:2],final,seq[-1,:2]))
        rest=27 # 1.4 seconds of startup settling at 20 Hz
        checks['initial_'+name]=math.dist(seq[rest,:2],pos)<.02
        if name in actor:
            n=actor.index(name)
            n_last=len(actor)-1-actor[::-1].index(name)
            e=stage_end[name]
            plan=read(run/('step%d'%n_last)/'plan.json')
            error=math.dist(seq[-1,:2],plan['landing'])
            stats['placement'][name]=error
            checks['final_pose_'+name]=error<.07 and abs(seq[-1,2]-seq[rest,2])<.015 and abs(np.degrees(angles[-1]-angles[rest]))<12.
            checks['stays_put_'+name]=np.max(np.linalg.norm(seq[e:,:2]-seq[e,:2],axis=-1))<.015
            checks['pre_shift_'+name]=np.max(np.linalg.norm(seq[rest:steps[n]['start_step']//6+28,:2]-seq[rest,:2],axis=-1))<.015
            checks['stable_'+name]=np.max(np.linalg.norm(seq[-20:,:2]-seq[-1,:2],axis=1))<.005 and np.min(rot[-20:].as_matrix()[:,2,2])>math.cos(math.radians(4.))
        else:
            checks['static_'+name]=np.max(np.linalg.norm(seq[rest:,:2]-seq[rest,:2],axis=-1))<.015
    planner.R=.03;planner.kernels.cache_clear()
    with np.load(R/'release01/inputs'/(task['scene']+'.npz')) as f:
        first,last=(planner.Scene(f,items,MODEL/'object_assets') for items in (items0,items1))
    begin=first.cell(start);end=first.cell(goal)
    checks['initially_blocked']=not first.connects([],begin,end)
    checks['final_connected']=last.connects([],begin,end)
    return checks,stats

def grade(run,dst):
    assert __debug__ and run.parent==dst.parent==RUNS and run.name.startswith('bkexp_') and not dst.exists()
    assert (run/'result.json').is_file()
    dst.mkdir()
    m=read(run/'manifest.json');r=read(run/'result.json');task=read(run/'task.json')
    rt=R/m['runtime']
    checks={};stats={};legs=[]
    report=dict(passed=False,urdf_success=False,task=m['task'],profile=m['profile'],source=run.name,checks=checks,
                stats=stats,stages=legs,physical_execution_authorized=False,code=sha(Path(__file__)),
                scope='One continuous G2 simulation. Every load and handoff is audited. Final scene built from all measured poses. Ideal torso remains a separate diagnostic.')
    try:
        assert rt.parent==R and not m['physical_execution_authorized'] and not r['physical_execution_authorized']
        assert m['source']==sha(MULTI/m['plan']/'summary.json')
        files=checksums(run/'inputs.sha256',(run,rt))
        assert all(run/f in files for f in ('manifest.json','controller.py','binding.py','stage_audit.py','grade.py','relay.py','resume.py'))
        from bk_source import V
        upstream=Path('/data20t/embodied/zzx/inter-nav-g2-20261220/src/basket_v1')
        checksums(rt/'inputs.sha256',(ROOT,V,MODEL,upstream))
        checksums(rt/'bound.sha256',(rt,))
        ctrl=(run/'controller.py').read_text()
        checks['single_initialization']=all(ctrl.count(s)==1 for s in ['world.reset(','robot.set_joint_positions(','robot.set_default_state(','robot.set_joint_velocities(','open_stage('])
        checks['no_override']=not any(s in ctrl for s in ['set_world_pose','set_local_pose','MakeMatrixXform','set_kinematic_enabled','set_linear_velocity','set_angular_velocity','set_joint_position_targets'])
        extra=m['plan'].startswith('split/')
        checks['full_count']=len(r['stages'])==len(m['keys'])==len(set(m['keys']))+int(extra) and 1<=len(set(m['keys']))<=3
        checks['episode_complete']=r['complete'] and not r.get('error') and r['task']==m['task'] and r['profile']==m['profile']
        checks['all_stages']=False
        for j,stage in enumerate(r['stages']):
            loc=run/('step%d'%j)
            rec=audit_one(loc,dst/('step%d'%j),rt,m)
            if not rec:break
            legs.append(dict(index=j,passed=rec['passed'],urdf_success=rec['urdf_success'],actor=rec['actor'],
                             track=rec['track'],stop_reason=rec['stop_reason'],last_phase=rec['last_phase'],
                             failed=[k for k,v in rec['checks'].items() if not v]))
        checks['all_stages']=len(legs)==len(m['keys']) and all(l['passed'] for l in legs)
        if checks['episode_complete'] and checks['full_count']:
            q,s=scene_checks(run,rt,m,task,r['stages'])
            checks.update(q);stats.update(s)
            checks['clock']=r['step']==r['stages'][-1]['step'] and abs(r['physics_seconds']-r['step']/120.)<1.e-7
        else:checks['final_connected']=False
        report['passed']=all(checks.values())
        report['urdf_success']=bool(report['passed'] and m['profile']=='urdf' and all(l['urdf_success'] for l in legs))
    except Exception:
        report['passed']=False;report['urdf_success']=False
        report['error']=traceback.format_exc()
        traceback.print_exc()
    report['checks']={k:bool(v) for k,v in checks.items()}
    report['hashes']={str(p.relative_to(run)):sha(p) for p in run.rglob('*') if p.is_file() and p.suffix in ('.json','.npz','.gz','.py','.sha256')}
    emit(dst/'summary.json',report)
    print('MULTI_GRADE',run.name,report['passed'],report['urdf_success'],[k for k,v in checks.items() if not v],flush=True)
    if report.get('error'):raise RuntimeError('Incomplete audit')

if __name__=='__main__':grade(*(Path(s).resolve() for s in sys.argv[1:3]))

