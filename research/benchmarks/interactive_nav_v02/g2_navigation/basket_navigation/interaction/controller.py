"""Basket V1-test, a single continuous G2 physics episode using a sealed,
marker-free local track and a separately validated upstream grasp configuration.
The target actor is associated for reporting, contact guards and validation only.
All commands use the estimated basket pose, measured robot and mapped routes.
"""
from pathlib import Path
import gzip
import os,sys,numpy as np,math,json,hashlib,traceback,time
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
ROOT=Path(os.environ['ROOT']);rt=Path(os.environ['G2_RT']);out=Path(os.environ['G2_OUT'])
# Each controller process owns its run once. Refuse a reused destination even if
# the surrounding shell is accidentally invoked again while jobs wind down.
run=out
assert run.parent==ROOT/'agents/vision/runs'
manifest=json.loads((run/'manifest.json').read_text())
with (run/'controller.started').open('x') as token:
    token.write(str(os.getpid()))
out=run/'step0'
if (out/'contact_points.jsonl.gz').exists() or (run/'result.json').exists():
    raise RuntimeError('Result slot already in use')
task=json.loads((rt/'task.json').read_text())
import subprocess,shutil
assert task['id']==os.environ['G2_TASK_ID'] and task['id']==manifest['task']
plan=json.loads((out/'plan.json').read_text())
layerfile=out/'layers.npz'
assert plan['task']==task['id'] and plan['key'].startswith('B') and plan['asset']=='basket_woven'
assert plan['scene']==task['id'][:3] and plan['spread_mm']<=20.
assert plan['motion']==hashlib.sha256((out/'motion.json').read_bytes()).hexdigest()
motion=json.loads((out/'motion.json').read_text())
mode=os.environ['BK_DRIVE'];assert mode in ('urdf','ideal_torso')
assert not plan['physical_execution_authorized'] and plan['release'].startswith('208f92aa')
assert plan['grid']==hashlib.sha256(layerfile.read_bytes()).hexdigest()
assert np.allclose(plan['start'],task['start_position_m'][:2]) and manifest['keys'][0]==plan['key']
count=len(manifest['keys']);repeat=False
assert len(set(manifest['keys'])) in (1,2,3)
assert count==len(set(manifest['keys']))+int(repeat)
if repeat:assert manifest['keys'][-2]==manifest['keys'][-1] and len(set(manifest['keys'][:-1]))==count-1
leg=0;start_step=0;summary=[];allposes=[];archived=False;session_error=None
profile=ROOT/'results/grasp_white01'
sys.path.insert(0,str(profile))
from fast_gravity_compensation import GravityCompensation
from g2_kinematics import Kinematics
DT=1/120;gpu=int(os.environ['G2_GPU'])
STEP=0;phase='init';frames=[];events=[];impulses={};fingers={};violations=[];times=[];qt=[];qref=[];bposes=[];oposes=[]
def save(file,x):(out/file).write_text(json.dumps(x,indent=2,allow_nan=False))
def rot(q):return Rotation.from_quat(np.roll(q,-1)).as_matrix()
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def tilt(r):return math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
def s7(u):return u**4*(35+u*(-84+u*(70-20*u)))
def d7(u):return 140*u**3*(1-u)**3
def yawof(r):return math.atan2(r[1,0],r[0,0])
def vec(nums):return [float(k) for k in nums]
sys.argv.extend(['--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4','--/persistent/physics/numThreads=3'])
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':gpu,'physics_gpu':gpu,'multi_gpu':False,'width':640,'height':400},experience=str(run/'physics.kit'))
t0=time.time()
result=dict(task=task['id'],scene=plan['scene'],track=plan['key'],complete=False,profile=mode,source_plan=os.environ['PLAN_NAME'],scope='Basket V1 test using estimated local identities and poses, public static room map, privileged simulation base pose and contact and abort signals. Actual solver iteration limits are recorded. Ideal torso available for a separate diagnostic. Not a benchmark or hardware success.',physical_execution_authorized=False)
save('task.json',task)
(run/'task.json').write_text(json.dumps(task,indent=2,allow_nan=False))
monitor=True;per_pad={}
result['deployment_seconds']=22.
result['gain_experiment']={'arm':[12000,480],'lift_duration_s':16.2,'basis':'same caps and guard as baseline'}
result['pad_guard']=dict(threshold_Ns=1.,metric='Sum of per-link impulse magnitudes per 120 Hz step, sim anomaly stop')
template=dict(result)
def archive():
    global archived
    if archived:return
    if 'stream' in globals() and not stream.closed:stream.close()
    result.update(index=leg,start_step=start_step,step=STEP,last_phase=phase,
        physics_seconds=(STEP-start_step)*DT,wall_seconds=time.time()-t0,n_bad_contacts=len(violations),
        max_static_torso_demand_nm=globals().get('maxtau'))
    save('events.json',events);save('contacts.json',impulses);save('violations.json',violations);save('samples.json',frames)
    if times:
        np.savez_compressed(out/'joint_history.npz',time_s=times,base_xyz_wxyz=bposes,object_xyz_wxyz=oposes,
            all_xyz_wxyz=np.asarray(allposes),actor_names=[n.split('/')[-1] for n in actors],
            joint=qt,command=qref,dof_names=names)
    save('result.json',result)
    summary.append(dict(index=leg,start_step=start_step,step=STEP,track=result['track'],
        actor=result.get('instrumented_actor'),complete=result['complete'],last_phase=phase,
        stop_reason=result.get('stop_reason'),error=result.get('error')))
    archived=True
    (run/'progress.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
class Stop(RuntimeError):pass
try:
    import omni.usd,omni.physx
    from pxr import UsdPhysics,PhysxSchema,UsdGeom,PhysicsSchemaTools
    from omni.isaac.core import World
    from omni.isaac.core.articulations import Articulation
    from omni.isaac.core.prims import RigidPrim
    from omni.isaac.core.utils.types import ArticulationAction
    omni.usd.get_context().open_stage(str(rt/'scene.usda'))
    stage=omni.usd.get_context().get_stage()
    # No use of episode placement, actor order, or optimistic relocation subset.
    # Select the actor for independent monitoring by proximity only.
    cache=UsdGeom.XformCache()
    actors=['/World/Objects/O0'+i for i in '123']
    initial_bundle=ROOT/'agents/vision/multi'/manifest['plan']
    # Pre-associate all targets for instrumentation and abort guards. Never pass
    # a simulator position or actor token into planning or local estimation.
    selected=[]
    for k,key in enumerate(manifest['keys']):
        p=json.loads((initial_bundle/('stage%d'%k)/'plan.json').read_text())
        assert p['key']==key and p['asset']=='basket_woven'
        if repeat and k==count-1:
            # The current actor remains dynamic after release and withdrawal.
            # Reuse its monitor only. Sensing must reacquire it before grasping.
            selected.append(selected[-1])
            continue
        def assigned_distance(name):
            v=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(name)).ExtractTranslation()
            return math.dist([float(v[0]),float(v[1])],p['expected_xy'])
        order=sorted(actors,key=assigned_distance)
        assert assigned_distance(order[0])<.035 and assigned_distance(order[1])>.25
        assert order[0] not in selected
        selected.append(order[0])
    objpath=selected[0]
    result['instrumented_actor']=objpath.split('/')[-1]
    result['other_actors']=[p.split('/')[-1]for p in actors if p!=objpath]
    control=os.environ.get('G2_TEST_MODE','fixed')
    assert control=='fixed'
    for path in actors:
        objprim=stage.GetPrimAtPath(path)
        assert UsdPhysics.RigidBodyAPI(objprim).GetRigidBodyEnabledAttr().Get()
        assert not UsdPhysics.RigidBodyAPI(objprim).GetKinematicEnabledAttr().Get()
        assert float(UsdPhysics.MassAPI(objprim).GetMassAttr().Get())==1.
        if path in selected:
            bodyapi=PhysxSchema.PhysxRigidBodyAPI.Apply(objprim)
            bodyapi.CreateSolverPositionIterationCountAttr(32);bodyapi.CreateSolverVelocityIterationCountAttr(8)
    result['mass_kg']=1.
    result['solver_position_velocity_iterations']=[32,8]
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/robot/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    stream=gzip.open(out/'contact_points.jsonl.gz','xt',compresslevel=1)
    def on_contact(headers,data):
        for h in headers:
            a=str(PhysicsSchemaTools.intToSdfPath(h.actor0));b=str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if b.startswith('/robot'):a,b=b,a
            if not a.startswith('/robot'):continue
            vals=[data[i] for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data)]
            wheel=a.startswith('/robot/chassis_') and 'wheel'in a and a.endswith('_link2')
            grasp=plan is not None and 'gripper_' in a and a.endswith('_link4') and b.startswith(objpath)
            for pt in vals:
                xyz=vec(pt.position);normal=vec(pt.normal);imp=vec(pt.impulse)
                hit=math.sqrt(sum(d*d for d in imp))
                if hit<=.001:continue
                support=wheel and b.startswith('/World/Environment/') and abs(normal[2])>.70 and xyz[2]<.08
                kind='support' if support else 'finger' if grasp else 'self' if b.startswith('/robot') else 'non_hand_object' if b.startswith(objpath) else 'environment'
                stream.write(json.dumps([STEP,phase,a,b,xyz,normal,imp],separators=(',',':'))+'\n')
                key=phase+'/'+kind
                rec=impulses.setdefault(key,dict(n=0,max_Ns=0.))
                rec['n']+=1
                if hit>rec['max_Ns']:rec.update(max_Ns=hit,step=STEP,a=a,b=b,normal=normal,xyz=xyz)
                if grasp:
                    short=a.split('/')[-1]
                    if monitor:
                        pad='_'.join(short.split('_')[:3])
                        per_pad[pad]=per_pad.get(pad,0.)+hit
                    fingers[short]=max(fingers.get(short,0.),hit)
                if not (support or grasp) and len(violations)<500:
                    violations.append(dict(step=STEP,phase=phase,kind=kind,a=a,b=b,impulse_Ns=hit,first_point_m=xyz,normal=normal))
    sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    for _ in range(4):app.update()
    world=World(physics_dt=DT,rendering_dt=1/30,stage_units_in_meters=1.)
    robot=world.scene.add(Articulation('/robot',name='g2'))
    handles={n:world.scene.add(RigidPrim(n,name=n.split('/')[-1])) for n in actors}
    obj=handles[objpath]
    rest=[handles[n] for n in actors if n!=objpath]
    initial=np.r_[task['start_position_m'][:2],.04];heading=task['start_yaw_rad']
    q0=np.array([math.cos(heading/2),0.,0.,math.sin(heading/2)])
    if 'static_start_support' in task:
        support=task['static_start_support']
        assert support['task']==task['id'] and np.allclose(support['start'],initial[:2])
        assert support['apply'] and support['valid'] and .04<=support['z']<.07
        assert abs(support['yaw']-heading)<1.e-8
        assert max(abs(support['roll']),abs(support['pitch']))<np.deg2rad(4.)
        initial[2]=support['z']
        q0=np.roll(Rotation.from_euler('xyz',[support['roll'],support['pitch'],heading]).as_quat(),1)
        result['start_support']=support
    robot.set_default_state(position=initial,orientation=q0)
    world.reset()
    assert all(abs(float(z.get_mass())-1.)<.00001 for z in handles.values())
    names=robot.dof_names
    kin=Kinematics(profile/'generated/g2_crs_omnipicker.urdf')
    grav=GravityCompensation()
    def vector(q):
        values=[]
        for n in names:
            m=kin.by_name[n]['mimic']
            values.append(q.get(m['joint'],0)*float(m.get('multiplier',1))+float(m.get('offset',0)) if m else q.get(n,0))
        return np.array(values,float)
    standby=vector(json.loads((rt/'pose.json').read_text()))
    robot.set_joint_positions(standby);robot.set_joint_velocities(np.zeros(len(names)))
    wheels=[i for i,n in enumerate(names) if 'wheel' in n and n.endswith('joint2')]
    steer=[next(j for j,m in enumerate(names) if m.split('_',1)[1]==names[i].split('_',1)[1].replace('joint2','joint1')) for i in wheels]
    assert len(wheels)==len(steer)==4
    active=np.array([i for i,n in enumerate(names) if not kin.by_name[n]['mimic'] and i not in wheels])
    arms=[i for i,n in enumerate(names) if not kin.by_name[n]['mimic'] and 'arm_' in n]
    body=[i for i,n in enumerate(names) if 'body_joint' in n]
    weights=[]
    for i,n in enumerate(names):
        j=kin.by_name[n]
        cap=min(2.,j['effort']) if 'gripper' in n else j['effort']
        if i in body and mode=='ideal_torso':cap=1e7
        weights.append([0.,0.,0.] if j['mimic'] else [0.,100.,cap] if i in wheels else [100000.,5000.,cap] if i in body else [10.,4.,cap] if 'gripper' in n else [12000.,480.,cap] if 'arm_' in n else [1000.,100.,cap])
    kp,kd,limit=np.array(weights).T
    robot.get_articulation_controller().set_gains(kps=kp,kds=kd)
    robot._articulation_view.set_max_efforts(limit[None,:])
    drive_log={n:list(map(float,w)) for n,w in zip(names,weights)}
    save('drives.json',drive_log)
    clock0=world.current_time
    t_index=world.current_time_step_index
    vref=np.zeros(3);maxtau=0.;stats={};lastpos=None
    def measure():
        pos,oq=robot.get_world_pose()
        return np.asarray(pos),rot(oq),np.asarray(oq)
    def boundary(label):
        global phase
        phase=label
        bp,br,bq=measure();op,oq=obj.get_world_pose()
        events.append(dict(phase=phase,t=STEP*DT,xy=vec(bp[:2]),yaw=yawof(br),object=vec(op),wall=round(time.time()-t0,2),bad_contacts=len(violations)))
        print('PHASE',leg,phase,round(STEP*DT,2),np.round(bp,5),round(yawof(br),5),np.round(op,5),'bad',len(violations),flush=True)
        save('events.json',events);save('contacts.json',impulses);save('violations.json',violations)
    def tick(q,drive=(0.,0.,0.),qd=None):
        global STEP,maxtau,lastpos
        bp,br,bq=measure();by=yawof(br);meas=robot.get_joint_positions()
        base=np.eye(4);base[:3,:3]=br;base[:3,3]=bp
        tau=grav.torques(dict(zip(names,meas)),base)
        rawtau=np.array([tau.get(n,0.) for n in names])
        maxtau=max(maxtau,float(np.max(np.abs(rawtau[body]))))
        comp=np.clip(rawtau,-limit,limit)
        robot._articulation_view.set_max_efforts((limit-np.abs(comp))[None,:])
        robot._articulation_view.set_joint_efforts(comp[None,:])
        vals=q.copy();vel=[];v,side,omega=drive
        for idx,j in zip(wheels,steer):
            n=names[idx];x=.23 if 'front' in n else -.23;y=.218 if 'lwheel' in n else -.218
            vx=v-omega*y;vy=side+omega*x
            raw=math.atan2(vy,vx) if abs(vx)+abs(vy)>1e-8 else meas[j]
            lo=kin.by_name[names[j]]['lower'];hi=kin.by_name[names[j]]['upper']
            cand=[raw+d*math.pi for d in range(-2,3) if lo+.01<=raw+d*math.pi<=hi-.01]
            an=min(cand,key=lambda c:abs(c-meas[j]))
            vals[j]=an
            vel.append(math.hypot(vx,vy)/.07*math.cos(an-raw)*math.cos(an-meas[j]))
        robot.apply_action(ArticulationAction(joint_positions=vals[active],joint_velocities=(np.zeros_like(vals) if qd is None else qd)[active],joint_indices=active))
        robot.apply_action(ArticulationAction(joint_velocities=np.array(vel),joint_indices=np.array(wheels)))
        if monitor:per_pad.clear()
        world.step(render=False)
        STEP+=1
        if per_pad and max(per_pad.values())>1.:
            result['pad_guard']['event']=dict(contact_step=STEP-1,pad_Ns=per_pad.copy(),stop_step=STEP)
            raise Stop('single-pad impulse alarm during probe')
        if STEP%6==0:
            bp,br,bq=measure();op,oq=obj.get_world_pose();m=robot.get_joint_positions();bt=tilt(br)
            if not np.isfinite(np.r_[m,bp,op,bq,oq]).all():raise Stop('nonfinite dynamics')
            if abs(world.current_time-clock0-STEP*DT)>.0001 or world.current_time_step_index-t_index!=STEP:raise Stop('timebase mismatch')
            r=dict(grav_torso_nm=vec(rawtau[body]),max_body_angle_deg=math.degrees(float(np.max(abs(m[body])))),t=STEP*DT,step=STEP,phase=phase,base=vec(bp),yaw=yawof(br),base_tilt=bt,speed=float(np.linalg.norm(robot.get_linear_velocity()[:2])),angular=float(np.linalg.norm(robot.get_angular_velocity())),object=vec(op),object_tilt=tilt(rot(oq)),object_yaw=yawof(rot(oq)),arm_error_rad=float(np.max(np.abs(m[arms]-q[arms]))),body_error_rad=float(np.max(np.abs(m[body]-q[body]))),fingers=dict(fingers),drive=vec(drive),others=[vec(z.get_world_pose()[0]) for z in rest])
            poses=np.asarray([np.concatenate(handles[n].get_world_pose()) for n in actors])
            if not np.isfinite(poses).all():raise Stop('invalid actor state')
            allposes.append(poses)
            frames.append(r);fingers.clear()
            times.append(r['t']);bposes.append(np.r_[bp,bq]);oposes.append(np.r_[op,oq]);qt.append(m);qref.append(vals)
            if STEP%600==0:
                print('SAMPLE',round(r['t'],1),phase,bp.round(4),np.round(op,4),round(r['arm_error_rad'],4),round(r['body_error_rad'],4),'bad',len(violations),flush=True)
            if r['object_tilt']>27.:raise Stop('excessive object tilt')
            if bt>5 or r['body_error_rad']>.15 or r['arm_error_rad']>.35:raise Stop('excessive tilt or tracking error')
            if any(v['impulse_Ns']>.1 and v['kind']!='self' and not ('wheel' in v['a'] and abs(v['first_point_m'][2])<.002) for v in violations) or len(violations)>20:raise Stop('unwanted force contact')
            if (out/'STOP').exists() or (run/'STOP').exists():raise Stop('requested stop')
    def pause(q,sec):
        for _ in range(round(sec/DT)):tick(q)
    def drive_to(q,xy,yaw,maxv=.15,tol=.0007,maxsec=32.):
        xy=np.asarray(xy)
        stable=0;last=np.zeros(3);idle=0;anchor=measure()[0][:2].copy()
        best_dist=float('inf');last_good=0
        for j in range(round(maxsec/DT)):
            pos,r,quat=measure()
            assert control=='fixed'
            e=xy-pos[:2];ea=wrap(yaw-yawof(r))
            d=np.linalg.norm(e)
            if phase=='carry':
                if d<best_dist-.004:best_dist=d;last_good=j
                if (j-last_good)*DT>18.:raise Stop('less than 4 mm of loaded driving progress in 18 seconds')
            v=min(maxv,max(.0035,1.65*d),math.sqrt(max(0.,.28*d)))
            vw=v*e/max(1e-9,d)
            vbody=r[:2,:2].T@vw
            desired=np.r_[vbody,np.clip(1.8*ea,-.25,.25)]
            if d>max(.004,tol*1.8) and phase in ('initial_route','navigate_to_bay','exit','approach','to_fold_bay','carry'):
                if math.dist(pos[:2],anchor)>.006:anchor=pos[:2].copy();idle=0
                else:idle+=1
                if idle>120:
                    # A low-speed lateral oscillation breaks wheel alignment deadlocks.
                    t=(idle-120)*DT
                    lateral=np.array([-vbody[1],vbody[0]])
                    gain=(.14 if phase=='carry' else .32)
                    desired[:2]+=lateral*gain*math.sin(5.*t)
                    desired[:2]*=min(1.,maxv/max(1e-9,np.linalg.norm(desired[:2])))
            if phase=='turn' and d<.004 and abs(ea)>.0017 and j>3/DT:
                desired[2]=np.clip(4.0*ea+.008*np.sign(ea),-.20,.20)
            cmd=last+np.clip(desired-last,[-.17*DT,-.17*DT,-.4*DT],[.17*DT,.17*DT,.4*DT])
            if d<tol+(.0007 if stable else 0.) and abs(ea)<max(tol,.0006)+(.0004 if stable else 0.):
                cmd[:]=0;stable+=1
            else:stable=0
            last=cmd
            tick(q,cmd)
            if stable>12:return
        raise Stop('precision docking timeout '+str([d,ea]))
    from binding import advance,read,sha
    for leg in range(count):
        if leg:
            assert archived and STEP%6==0
            start_step=STEP
            out=run/('step%d'%leg)
            phase='init';frames=[];events=[];impulses={};fingers={};violations=[];times=[];qt=[];qref=[];bposes=[];oposes=[];allposes=[]
            # Only the observation buffers and the monitored target change.
            # Same world, same articulation, same clock and subscriptions.
            plan=read(out/'plan.json');motion=read(out/'motion.json');layerfile=out/'layers.npz'
            objpath=selected[leg];obj=handles[objpath]
            rest=[handles[n] for n in actors if n!=objpath]
            result=dict(template,track=plan['key'],mass_kg=1.,solver_position_velocity_iterations=[32,8],
                instrumented_actor=objpath.split('/')[-1],
                other_actors=[p.split('/')[-1]for p in actors if p!=objpath])
            result['pad_guard']=dict(threshold_Ns=1.,metric='Sum of per-link impulse magnitudes per 120 Hz step, sim anomaly stop')
            archived=False
            stream=gzip.open(out/'contact_points.jsonl.gz','xt',compresslevel=1)
            save('task.json',task);save('drives.json',drive_log)
            initial=np.array(plan['start']);heading=plan['yaw_rad']
            assert plan['task']==task['id'] and plan['key']==manifest['keys'][leg]
            assert plan['motion']==sha(out/'motion.json') and plan['grid']==sha(layerfile)
            assert not plan['physical_execution_authorized'] and plan['spread_mm']<=20.
            assert math.dist(initial,measure()[0][:2])<.001 and abs(wrap(heading-yawof(measure()[1])))<.001
        print('BEGIN_STAGE',leg,plan['key'],STEP,flush=True)
        boundary('settle')
        pause(standby,1.4)
        if np.linalg.norm(np.asarray(frames[-1]['base'][:2])-initial[:2])>.015 or abs(wrap(frames[-1]['yaw']-heading))>.02:raise Stop('incorrect original pose')
        home=frames[-1]
        reference_z=home['object'][2];result['initial_rest']=home['object']
        result['initial_association_residual_m']=math.dist(home['object'][:2],plan['expected_xy'])
        if result['initial_association_residual_m']>.035:raise Stop('association check after initial settling')
        from live_depth import scan
        from bk_local2 import estimate
        result['local_confirmation']='basket-local-v2'
        if 'exit_heading_deg' in plan:
            from pivotlib import replan_release as replan
        else:
            from bk_staged import replan
        query=omni.physx.get_physx_scene_query_interface()
        def check(where,xy):
            bp,br,_=measure()
            files=[scan(query,out/where,i,bp,br,deg,width=288,height=180) for i,deg in enumerate([68.,83.])]
            info=estimate(files,np.array(xy),plan['asset'],plan['object_yaw_deg'],'verify' if where=='pre_scan' else 'released')
            save(where+'.json',info)
            print('VERIFY',where,info.get('status'),info.get('xy_residual_m'),info.get('min_heading_error_deg'),flush=True)
            if not info['accepted']:raise Stop('no matching basket in '+where)
            if where=='pre_scan' and (info['xy_residual_m']>.015 or info['min_heading_error_deg']>5.):raise Stop('insufficient confirmation for basket precision docking')
            return info
        def change(joints,T):
            spline=PchipInterpolator(np.linspace(0.,1.,len(joints)),np.stack(joints),axis=0)
            steps=round(T/DT)
            for i in range(steps):
                u=(i+1.)/steps;y=s7(u);rate=d7(u)/T
                tick(spline(y),qd=spline(y,nu=1)*rate)
        sy=wrap(math.radians(plan['base_yaw_deg']))
        def follow(q,path,yaw,speed=.12):
            for target in path['waypoints'][1:]:
                drive_to(q,target,yaw,speed,.005,15.+2.0*math.dist(measure()[0][:2],target)/speed)
        def bilateral(state):
            return all(any(t.startswith('gripper_'+s+'_') for t in state['fingers'])for s in 'lr')
        opn=vector(motion['open'])
        from floor_paths import before_routes,after_routes
        route_patch=before_routes(plan,layerfile)
        save('terrain_in.json',route_patch)
        plan=dict(plan,**route_patch['updates'])
        print('TERRAIN_IN',leg,list(route_patch['updates']),flush=True)
        boundary('initial_route')
        if 'descent' in plan:
            for at in plan['entry']['waypoints'][1:-1]:
                drive_to(standby,at,heading,.12,.0010,40.)
            ramp=plan['descent']
            assert ramp['speed']<=.40 and ramp['accel']<=.5 and ramp['brake']<=1.35
            assert .008<=ramp['edge_height_m']<=.015
            normal=np.array(ramp['normal']);lateral=np.array([-normal[1],normal[0]])
            start=np.array(plan['entry']['waypoints'][-2])
            direction=np.array([math.cos(heading),math.sin(heading)])
            if not ramp.get('crab'):assert abs(normal@direction)>.998 if ramp['fore'] else abs(normal@direction)<.012
            sign=float(np.sign(direction[0]*normal[1]-direction[1]*normal[0]))
            along=(float(np.sign(normal@direction)),0.) if ramp['fore'] else (0.,sign)
            if ramp.get('crab'):along=(float(normal@direction),sign*math.sqrt(max(0.,1.-float(normal@direction)**2)))
            pause(standby,.35)
            # Turn all wheels across the carpet before accelerating. With a
            # zero drive the steering servo would retain the tangent angles.
            for j in range(round(.65/DT)):tick(standby,(along[0]*.0015,along[1]*.0015,0.))
            vel=0.;braking=False;integral=0.
            for j in range(round((3.+ramp['distance_to_lip_m']/ramp['speed'])/DT)):
                pt,ori,_=measure()
                travel=float(normal@(pt[:2]-start))
                cross=float(lateral@(pt[:2]-start))
                if travel>ramp['max_travel'] or abs(cross)>.008 or abs(wrap(yawof(ori)-heading))>.018:
                    raise Stop('paired-wheel descent tracking error')
                braking=braking or travel>=ramp['brake_after']
                if braking:vel=max(0.,vel-ramp['brake']*DT)
                else:vel=min(ramp['speed'],vel+ramp['accel']*DT)
                # Track the lateral line using measured pose. A constant crossfall
                # biases open-loop wheel commands on a long split-level lane.
                if ramp.get('regulate') and vel>.065:
                    integral=np.clip(integral+cross*DT,-.008,.008)
                    side=float(np.clip(-3.9*cross-4.6*integral,-.075*vel,.075*vel))
                    omega=float(np.clip(3.4*wrap(heading-yawof(ori)),-.04,.04))
                    v=ori[:2,:2].T@(normal*vel+lateral*side)
                    tick(standby,(v[0],v[1],omega))
                else:tick(standby,(along[0]*vel,along[1]*vel,0.))
                if braking and vel==0.:break
            else:raise Stop('paired-wheel descent timeout')
            pause(standby,.55)
            pt,ori,_=measure()
            travel=float(normal@(pt[:2]-start))
            if not ramp['distance_to_lip_m']+.048<=travel<=ramp['max_travel'] or tilt(ori)>.8 or abs(lateral@(pt[:2]-start))>.008 or abs(wrap(yawof(ori)-heading))>.018:
                raise Stop('paired-wheel descent incomplete')
            result['descent_end_m']=travel
            print('DESCENT',leg,travel,flush=True)
            drive_to(standby,plan['turn'],heading,.12,.0010,35.)
        else:
            follow(standby,plan['entry'],heading)
        boundary('turn')
        drive_to(standby,plan['turn'],sy,.028,.0018,38.)
        pause(standby,.4)
        boundary('navigate_to_bay')
        follow(standby,plan['ingress'],sy)
        drive_to(standby,plan['unfold_xy'],sy,.045,.0012,12.)
        pause(standby,.6)
        boundary('unfold')
        unfolding=[standby]+([vector(motion['elbows'])] if 'elbows' in motion else [])+[opn]
        result['deployment_seconds']=32. if len(unfolding)==3 else 22.
        change(unfolding,result['deployment_seconds']);pause(opn,.8)
        boundary('approach')
        follow(opn,plan['open_path'],sy,.083)
        drive_to(opn,plan['stand'],sy,.045,.001,12.)
        pause(opn,.6)
        boundary('dock')
        drive_to(opn,plan['pick'],sy,.042,.0006,15.)
        pause(opn,1.15)
        boundary('verify_target')
        before=check('pre_scan',plan['expected_xy'])
        if frames[-1]['fingers']:raise Stop('early finger contact')
        from wrist import retarget
        bp,br,_=measure()
        motion,correction=retarget(motion,plan,before,bp,yawof(br))
        save('wrist.json',correction)
        opn,pre,touch,closed=[vector(motion[k])for k in ('open','pre','touch','close')]
        # Same kinematics, actuator gains, effort caps, simulation and contact guards.
        # Intercept only the two revolute closure setpoints of the baseline grip.
        # Approach slows before first touch. Partial closure continues during transport.
        pad_keys=('idx31_gripper_l_inner_joint1','idx71_gripper_r_inner_joint1')
        pad_goal=(-.038,-.078)
        def pad_vector(state,angles):
            assert all(key in state for key in pad_keys)
            return vector(dict(state,**dict(zip(pad_keys,angles))))
        for state in [motion['close'],*motion['lift']]:
            assert all(abs(state[key])<1e-6 for key in pad_keys)
        assert all(abs(motion['touch'][key]+.785)<1e-6 for key in pad_keys)
        pad_near=pad_vector(motion['touch'],(-.335,-.335))
        closed=pad_vector(motion['close'],pad_goal)
        lifted=[closed]+[pad_vector(z,pad_goal) for z in motion['lift']]
        result['pad_policy']=dict(version='gentle-1',approach_s=2.0,closing_s=4.6,
                            near_rad=-.335,hold_rad=list(pad_goal),source_motion=plan['motion'])
        held=lifted[-1]
        assert np.allclose(standby,vector(motion['standby'])) and len(lifted)==9
        boundary('lean')
        change([opn,pre],13.)
        pause(pre,1.1)
        if frames[-1]['fingers']:raise Stop('pre-grasp contact')
        boundary('lower')
        change([pre,touch],5.2)
        pause(touch,.4)
        boundary('pinch')
        change([touch,pad_near],2.0)
        change([pad_near,closed],4.6)
        pause(closed,1.4)
        result['pinch_frames']=sum(bilateral(t)for t in frames[-20:])
        if result['pinch_frames']<5:raise Stop('no bilateral contact before lift')
        boundary('lift')
        change(lifted,16.2)
        boundary('hold')
        pause(held,3.1)
        result['hold_min_m']=min(t['object'][2]-reference_z for t in frames[-60:])
        result['hold_both_frames']=sum(bilateral(t) for t in frames[-60:])
        if result['hold_min_m']<.15 or result['hold_both_frames']<30:raise Stop('unstable three-second hold')
        boundary('carry')
        if 'carry_path' in plan:
            for aim in plan['carry_path']['waypoints'][1:-1]:
                drive_to(held,aim,sy,.045,.0012,15.+2*math.dist(measure()[0][:2],aim)/.045)
        drive_to(held,plan['drop'],sy,.045,.0012,15.+2*plan['distance_m']/.045)
        pause(held,1.2)
        if min(x['object'][2]-reference_z for x in frames[-18:])<.13:raise Stop('dropped during transport')
        # Sense the suspended object before descent. The contact monitor
        # is unchanged and the two range witnesses contain no actor names.
        from wrist import suspended,extend_motion
        bp,br,_=measure()
        files=[scan(query,out/'suspended',i,bp,br,deg,width=288,height=180) for i,deg in enumerate([68.,83.])]
        fit=suspended(files,plan)
        if fit['reach']>.002:
            from bk_staged import line,valid
            with np.load(layerfile) as geom:
                a=np.array([math.cos(sy),math.sin(sy)])*fit['reach']
                segment=line(geom['origin'],bp[:2],a)
                if valid(geom['carry'] & geom['arc'],segment):
                    adjusted,dx=extend_motion(motion,fit['reach'])
                    if dx>.002:
                        closed=pad_vector(adjusted['close'],pad_goal)
                        raised=[closed]+[pad_vector(z,pad_goal) for z in adjusted['lift']]
                        change([held,raised[-1]],2.+dx*55.)
                        lifted=raised
                        pre=vector(adjusted['pre']);touch=vector(adjusted['touch'])
                        fit['applied']=dx
        save('suspended.json',fit)
        boundary('lower_load')
        # End slightly above floor, keeping the same hand pose during release.
        delta_open=.24*(lifted[1]-closed)
        seat=closed+delta_open
        seat_open=touch+delta_open
        result['release_policy']='interpolated low release v1'
        change(lifted[:0:-1]+[seat],16.2);pause(seat,.12)
        boundary('release')
        change([seat,seat_open],3.5);pause(seat_open,1.)
        boundary('raise_hands')
        change([seat_open,pre],5.2);pause(pre,.6)
        if frames[-1]['fingers']:raise Stop('finger contact after lift-off')
        boundary('stand_upright')
        change([pre,opn],13.);pause(opn,1.4)
        boundary('verify_release')
        after=check('post_scan',plan['landing'])
        origin=vec(measure()[0])
        raw=replan(plan,layerfile,after,origin)
        save('replan.raw.json',dict(base=origin,path=raw))
        departure=after_routes(plan,layerfile,after,raw)
        save('terrain_out.json',departure)
        back=dict(raw,**departure['updates'])
        print('TERRAIN_OUT',leg,list(departure['updates']),flush=True)
        save('replan.json',back)
        if not back['found']:raise Stop('no feasible retreat after measurement')
        boundary('withdraw')
        drive_to(opn,back['retreat'],sy,.042,.0014,14.)
        pause(opn,.6)
        boundary('to_fold_bay')
        follow(opn,back['to_fold'],sy,.085)
        drive_to(opn,back['fold_xy'],sy,.035,.001,12.)
        pause(opn,.55)
        boundary('fold')
        change(unfolding[::-1],result['deployment_seconds']);pause(standby,1.)
        boundary('exit')
        follow(standby,back['exit'],sy,.118)
        end_yaw=sy
        if 'exit_heading_deg' in plan:
            assert 'pivot' in back and back['exit_heading_deg']==plan['exit_heading_deg']
            drive_to(standby,back['pivot'],sy,.035,.001,15.)
            pause(standby,.5)
            while STEP%6:tick(standby)
            begin_turn=STEP
            end_yaw=wrap(math.radians(back['exit_heading_deg']))
            drive_to(standby,back['pivot'],end_yaw,.028,.0018,38.)
            pause(standby,.5)
            while STEP%6:tick(standby)
            result['pivot']={'start_step':begin_turn,'finish_step':STEP,'goal_deg':back['exit_heading_deg']}
            follow(standby,back['after_turn'],end_yaw,.085)
        drive_to(standby,plan['goal'],end_yaw,.05,.006,12.)
        boundary('rest');pause(standby,2.2)
        while STEP%6:tick(standby)
        result['goal_error_m']=math.dist(frames[-1]['base'][:2],plan['goal'])
        if leg==count-1:
            assert np.allclose(plan['goal'],task['goal_position_m'][:2])
            if math.dist(frames[-1]['base'][:2],task['goal_position_m'][:2])>.055:raise Stop('missed the original goal')
        result['landing_error_m']=math.dist(frames[-1]['object'][:2],plan['landing'])
        result['lift_m']=max(t['object'][2]for t in frames)-reference_z
        if result['goal_error_m']>.055:raise Stop('missed the navigation goal')
        bp,br,_=measure()
        assert abs(world.current_time-clock0-STEP*DT)<.0001 and world.current_time_step_index-t_index==STEP
        ans=advance(run,rt,leg,bp[:2],yawof(br))
        assert world.current_time_step_index-t_index==STEP
        print('HANDOFF',leg,ans['status'],STEP,flush=True)
        boundary('done')
        result['complete']=True
        archive()
except Stop as exc:
    result['stop_reason']=str(exc)
    session_error=str(exc)
    print('STOP',str(exc),flush=True)
except Exception:
    session_error=traceback.format_exc()
    result['error']=session_error
    traceback.print_exc()
finally:
    archive()
    ok=not session_error and len(summary)==count and all(z['complete'] for z in summary)
    final=dict(task=task['id'],profile=mode,complete=ok,step=STEP,physics_seconds=STEP*DT,wall_seconds=time.time()-t0,
        stages=summary,error=session_error,physical_execution_authorized=False)
    (run/'result.json').write_text(json.dumps(final,indent=2,allow_nan=False))
    print('MULTI_END',ok,leg,phase,session_error,flush=True)
    app.close()

