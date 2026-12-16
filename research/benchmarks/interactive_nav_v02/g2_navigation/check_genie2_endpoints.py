"""Physical endpoint diagnostics; no full navigation/manipulation success claim."""
import argparse,hashlib,json,math,os,sys,time,traceback
from pathlib import Path
import numpy as np

ap=argparse.ArgumentParser()
for name in ('runtime','template','model','out'):ap.add_argument('--'+name,type=Path,required=True)
ap.add_argument('--scene',required=True);ap.add_argument('--gpu',type=int,required=True)
ap.add_argument('--tasks',nargs='*');ap.add_argument('--modes',nargs='*',default=['start_hold_turn','goal_hold','goal_approach'])
ap.add_argument('--hard-reset',action='store_true');ap.add_argument('--negative-control',action='store_true')
a=ap.parse_args()
code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
assert a.gpu in range(5),'GPUs 5, 6, 7 are forbidden'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(str(i) for i in range(a.gpu+1))
a.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(Path(__file__).parent));sys.path.insert(0,str(Path(__file__).parent.parent))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':a.gpu,'physics_gpu':a.gpu,'multi_gpu':False,'width':640,'height':480})
try:
 import omni.usd,omni.physx
 from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools,Gf
 from omni.isaac.core import World
 from omni.isaac.core.articulations import Articulation
 from omni.isaac.core.prims import RigidPrim
 from omni.isaac.core.utils.types import ArticulationAction
 from scipy.spatial import cKDTree
 from shapely.geometry import Polygon
 import shapely
 import upgrade_connectivity as uc
 from g2_kinematics import Kinematics,transform
 uc.R=.03
 scene=a.runtime/a.scene;d=json.loads((scene/'episodes.json').read_text());g=dict(np.load(scene/'evaluation_grid.npz'))
 tasks=[t for t in d['tasks'] if not a.tasks or t['id'] in a.tasks]
 if a.negative_control:
  task=dict(tasks[0]);task.update(id=a.scene+'-NEGATIVE-OBJECT-OVERLAP',start_position_m=[*d['objects'][0]['position_m'][:2],0.]);tasks=[task];a.modes=['start_hold_turn']
 pose=json.loads((a.template/'pose.json').read_text());k=Kinematics(a.model/'generated/g2_crs_omnipicker.urdf')
 fp=json.loads((a.template/'g2_collision_footprint.json').read_text());vertices=np.asarray(fp['vertices']);radius=float(np.linalg.norm(vertices,axis=1).max())
 occupancy={};trees={}
 for state,field in [('initial','cell'),('parked','parking_cell')]:
  mask=g['blocked'].copy()
  for obj in d['objects']:
   kernel=uc.asset_kernels(a.model/'object_assets'/(obj['asset_id']+'.npz'),obj['yaw_deg'])['full'];mask|=uc.stamp(mask.shape,kernel,obj[field])
  xy=g['origin']+np.argwhere(mask)[:,::-1]*.03;trees[state]=cKDTree(xy);occupancy[state]=xy
 def gap(xy,yaw,state):
  xy=np.asarray(xy);ids=trees[state].query_ball_point(xy,radius+.6)
  if not ids:return .6
  c,s=math.cos(yaw),math.sin(yaw);poly=Polygon(vertices@np.array([[c,s],[-s,c]])+xy)
  return float(np.min(shapely.distance(poly,shapely.points(occupancy[state][ids])))-.03/math.sqrt(2))
 def wrap(x):return math.atan2(math.sin(x),math.cos(x))
 def quat(yaw):return np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)])
 # One exact prepared robot; scene and robot defaults are reset for each independent trial.
 layer=Usd.Stage.CreateInMemory();layer.GetRootLayer().subLayerPaths=[str(scene/'physics_only.usdc')]
 layer.DefinePrim('/robot','Xform').GetReferences().AddReference(str(a.template/'robot.usdc'),'/robot')
 overlay=a.out/'scene.usda';layer.GetRootLayer().Export(str(overlay));omni.usd.get_context().open_stage(str(overlay));stage=omni.usd.get_context().get_stage()
 # Diagnose near-floor structures omitted by the benchmark's 0.12m height band.
 # Keep this separate from the original approach screen, so actual physics still
 # tests the frozen task rather than silently avoiding a failed initialization.
 import cv2
 low=np.zeros(g['floor'].shape,np.uint8);cache=UsdGeom.XformCache();low_meshes=[]
 for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
  if not str(prim.GetPath()).startswith('/World/Environment/') or not prim.IsA(UsdGeom.Mesh):continue
  # GRScenes applies CollisionAPI to the enclosing Instance Xform, not always
  # to its descendant Mesh. Respect that collider ownership chain.
  owner=prim;enabled=False
  while owner and str(owner.GetPath()).startswith('/World/Environment'):
   if owner.HasAPI(UsdPhysics.CollisionAPI):
    enabled=UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is not False;break
   owner=owner.GetParent()
  if not enabled:continue
  mesh=UsdGeom.Mesh(prim);v=np.asarray(mesh.GetPointsAttr().Get(),float)
  if v.ndim!=2 or not len(v):continue
  mat=np.asarray(cache.GetLocalToWorldTransform(prim));v=v@mat[:3,:3]+mat[3,:3]
  if v[:,2].min()>.12 or v[:,2].max()<=.015:continue
  counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());tri=[];off=0
  if (counts==3).all():tri=ids.reshape(-1,3)
  else:
   for n in counts:
    face=ids[off:off+n];off+=n;tri.extend((face[0],face[j],face[j+1]) for j in range(1,n-1))
   tri=np.asarray(tri,dtype=int)
  if not len(tri):continue
  vv=v[tri];hi=vv[:,:,2].max(1);lo=vv[:,:,2].min(1);keep=(hi>.015)&(hi<=.12)&(lo<.12)
  if keep.any():
   for polygon in np.rint((vv[keep,:,:2]-g['origin'])/.03).astype(np.int32):cv2.fillConvexPoly(low,polygon,1)
   low_meshes.append(str(prim.GetPath()))
 np.savez_compressed(a.out/'low-obstacle-diagnostic.npz',blocked=low,origin=g['origin'],resolution=.03)
 (a.out/'low-obstacle-sources.json').write_text(json.dumps(low_meshes,indent=2))
 for state in ('initial','parked'):
  xy=g['origin']+np.argwhere(low)[:,::-1]*.03;points=np.vstack((occupancy[state],xy));occupancy[state+'_low']=points;trees[state+'_low']=cKDTree(points)
 first=tasks[0];firstpos=np.array([0.,0.,100.]) # Collision-free staging during initial physics initialization
 fk=k.fk(pose,transform(firstpos,(0,0,first['start_yaw_rad'])))
 for prim in stage.Traverse():
  if str(prim.GetPath()).startswith('/robot/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
   if prim.GetName() in fk:UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(fk[prim.GetName()].T.tolist()))
   PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
 for _ in range(3):app.update()
 world=World(physics_dt=1/120,rendering_dt=1/30,stage_units_in_meters=1.)
 robot=world.scene.add(Articulation('/robot',name='genie2'))
 robot.set_default_state(position=firstpos,orientation=quat(first['start_yaw_rad']))
 objects=[world.scene.add(RigidPrim('/World/Objects/'+o['instance_id'],name=o['instance_id'])) for o in d['objects']]
 world.reset();names=robot.dof_names
 q=np.array([pose.get(k.by_name[n]['mimic']['joint'],0)*float(k.by_name[n]['mimic'].get('multiplier',1))+float(k.by_name[n]['mimic'].get('offset',0)) if k.by_name[n]['mimic'] else pose.get(n,0) for n in names])
 wheels=[i for i,n in enumerate(names) if 'wheel' in n and n.endswith('joint2')];steers=[i for i,n in enumerate(names) if 'wheel' in n and n.endswith('joint1')]
 active=[i for i,n in enumerate(names) if not k.by_name[n]['mimic'] and i not in wheels];held=[i for i in active if i not in steers]
 assert len(wheels)==len(steers)==4
 kp=np.array([0 if i in wheels or k.by_name[n]['mimic'] else 100000 if 'body_joint' in n else 1000 for i,n in enumerate(names)],float)
 kd=np.array([0 if k.by_name[n]['mimic'] else 5000 if 'body_joint' in n else 100 for n in names],float)
 effort=np.array([[0 if k.by_name[n]['mimic'] else k.by_name[n]['effort'] for n in names]])
 robot.set_joints_default_state(positions=q,velocities=np.zeros(len(names)))
 current=None
 def on_contact(headers,data):
  if current is None:return
  for h in headers:
   x=str(PhysicsSchemaTools.intToSdfPath(h.actor0));y=str(PhysicsSchemaTools.intToSdfPath(h.actor1))
   if not (x.startswith('/robot') or y.startswith('/robot')):continue
   for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
    v=data[j];impulse=float(np.linalg.norm(v.impulse))
    if impulse<=.001:continue
    self_contact=x.startswith('/robot') and y.startswith('/robot')
    support=not self_contact and abs(v.normal[2])>.7 and v.position[2]<.08
    if support:current['support_force_points']+=1;continue
    key='self_force_points' if self_contact else 'non_support_force_points';current[key]+=1
    current['max_bad_impulse_ns']=max(current['max_bad_impulse_ns'],impulse)
    if len(current['contacts'])<2000:current['contacts'].append({'t':current['time'],'phase':current['phase'],'actor0':x,'actor1':y,'position':list(v.position),'normal':list(v.normal),'impulse_ns':impulse,'separation_m':float(v.separation),'self':self_contact})
 subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
 def actuate(v,side,omega):
  targets=q.copy();measured=robot.get_joint_positions();speeds=[]
  for idx in wheels:
   n=names[idx];si=next(i for i in steers if names[i].split('_',1)[1]==n.split('_',1)[1].replace('joint2','joint1'))
   x=.23 if 'front' in n else -.23;y=.218 if 'lwheel' in n else -.218;vx=v-omega*y;vy=side+omega*x
   raw=math.atan2(vy,vx) if abs(vx)+abs(vy)>1e-8 else measured[si]
   lower,upper=k.by_name[names[si]]['lower'],k.by_name[names[si]]['upper'];choices=[raw+j*math.pi for j in range(-2,3) if lower+.01<=raw+j*math.pi<=upper-.01]
   target=min(choices,key=lambda x:abs(x-measured[si]));targets[si]=target
   speeds.append(math.hypot(vx,vy)/.07*math.cos(target-raw)*math.cos(target-measured[si]))
  robot.apply_action(ArticulationAction(joint_positions=targets[active],joint_indices=np.array(active)))
  robot.apply_action(ArticulationAction(joint_velocities=np.array(speeds),joint_indices=np.array(wheels)))
 needs_hard_reset=False
 for task in tasks:
  goal=np.asarray(task['goal_position_m'][:2]);route=np.asarray(task['reference_route_xy_m']);terminal_yaw=math.atan2(*(route[-1]-route[-2])[::-1])
  final_state='parked' if task['class']=='interaction_required' else 'initial'
  for mode in a.modes:
   dest=a.out/(task['id']+'-'+mode+'.json')
   if dest.exists():
    assert json.loads(dest.read_text()).get('runner_sha256')==code_sha,'Use a new output directory after changing the checker'
    continue
   state='initial' if mode=='start_hold_turn' else final_state
   xy=np.asarray(task['start_position_m'][:2]) if mode=='start_hold_turn' else goal.copy();yaw=float(task['start_yaw_rad']) if mode=='start_hold_turn' else terminal_yaw
   approach=None
   if mode=='goal_approach':
    # A local endpoint-space test, not a navigation-policy evaluation: choose a
    # collision-screened 0.75m straight entrance, preferring the reference tangent.
    for offset in [0]+[s*i*math.pi/8 for i in range(1,9) for s in (1,-1)]:
     angle=terminal_yaw+offset;direction=np.array([math.cos(angle),math.sin(angle)]);start=goal-.75*direction
     gaps=[gap(start+t*direction,angle,state) for t in np.linspace(0,.75,31)]
     if min(gaps)>=.025:
      xy=start;yaw=angle;approach={'length_m':.75,'heading_offset_rad':offset,'minimum_screened_gap_m':min(gaps),'start_xy_m':start.tolist()};break
    if approach is None:
     dest.write_text(json.dumps({'task':task['id'],'mode':mode,'state':state,'passed':False,'reason':'no_0_75m_straight_entrance_with_0_025m_margin','runner_sha256':code_sha,'source_episode_sha256':hashlib.sha256((scene/'episodes.json').read_bytes()).hexdigest(),'scope':'Straight local approach unavailable; curved arrival not evaluated'},indent=2));print(task['id'],mode,'NO_STRAIGHT_ENTRANCE',flush=True);continue
   current=None;robot.set_default_state(position=np.r_[xy,.04],orientation=quat(yaw))
   for body,obj in zip(objects,d['objects']):body.set_default_state(position=np.asarray(obj['parking_position_m' if state=='parked' else 'position_m']),orientation=quat(math.radians(obj['yaw_deg'])))
   actual_hard_reset=a.hard_reset or needs_hard_reset;world.reset(soft=not actual_hard_reset);robot.set_world_pose(position=np.r_[xy,.04],orientation=quat(yaw));robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros(len(names)));robot.set_linear_velocity(np.zeros(3));robot.set_angular_velocity(np.zeros(3))
   object_reset_audit=[]
   for body,obj in zip(objects,d['objects']):
    expected=np.asarray(obj['parking_position_m' if state=='parked' else 'position_m']);expected_q=quat(math.radians(obj['yaw_deg']))
    # World.reset reinitializes RigidPrimView and overwrites its default state in
    # Isaac Sim 4.2. Explicitly restore all bodies AFTER that operation.
    body.set_world_pose(position=expected,orientation=expected_q);body.set_linear_velocity(np.zeros(3));body.set_angular_velocity(np.zeros(3))
    op,oq=map(np.asarray,body.get_world_pose());pe=float(np.linalg.norm(op-expected));qe=float(min(np.linalg.norm(oq-expected_q),np.linalg.norm(oq+expected_q)))
    object_reset_audit.append(dict(instance_id=obj['instance_id'],position=op.tolist(),expected_position=expected.tolist(),position_error_m=pe,orientation_error=qe))
    assert pe<1e-4 and qe<1e-4,('Object reset mismatch',obj['instance_id'],pe,qe)
   robot.get_articulation_controller().set_gains(kps=kp,kds=kd);robot._articulation_view.set_max_efforts(effort)
   p0,o0=robot.get_world_pose();reseterror=float(np.linalg.norm(np.asarray(p0)-np.r_[xy,.04]));resetjoint=float(np.max(np.abs(robot.get_joint_positions()-q)))
   current={'contacts':[],'support_force_points':0,'non_support_force_points':0,'self_force_points':0,'max_bad_impulse_ns':0.,'time':0.,'phase':'hold'}
   samples=[];reason='timeout';quiet=0;hold_summary=None;command=np.zeros(3);startclock=time.time();physics_start=world.current_time
   abort_state=None
   limit=25 if mode=='start_hold_turn' else 6 if mode=='goal_hold' else 18
   for step in range(limit*120+1):
    now=step/120;current['time']=now
    if step%12==0:
     if step%600==0:print('PROGRESS',task['id'],mode,now,flush=True)
     pos,orn=map(np.asarray,robot.get_world_pose());actualyaw=math.atan2(2*(orn[0]*orn[3]+orn[1]*orn[2]),1-2*(orn[2]**2+orn[3]**2))
     tilt=math.degrees(math.acos(float(np.clip(1-2*(orn[1]**2+orn[2]**2),-1,1))));speed=float(np.linalg.norm(robot.get_linear_velocity()));angular=float(np.linalg.norm(robot.get_angular_velocity()));err=float(max(abs(robot.get_joint_positions()[i]-q[i]) for i in held))
     distance=float(np.linalg.norm(pos[:2]-goal));drift=float(np.linalg.norm(pos[:2]-xy));stable=speed<.03 and angular<.05
     command=np.zeros(3);phase='hold'
     if not np.isfinite(np.r_[pos,orn,speed,angular,err]).all() or tilt>20 or pos[2]<-.1:
      reason='unstable';abort_state={'t':now,'position':[float(v) if np.isfinite(v) else None for v in pos],'tilt_deg':tilt if np.isfinite(tilt) else None,'nonfinite_state':not bool(np.isfinite(np.r_[pos,orn,speed,angular,err]).all())};break
     if mode=='start_hold_turn' and now>=5:
      if hold_summary is None:
       recent=[s for s in samples if s['t']>=4];hold_summary={'passed':bool(max(s['tilt_deg'] for s in samples)<5 and max(s['held_joint_error_rad'] for s in samples)<.05 and max(s['drift_m'] for s in samples)<.05 and all(s['speed_m_s']<.03 and s['angular_rad_s']<.05 for s in recent) and current['non_support_force_points']==0 and current['self_force_points']==0),'non_support_force_points':current['non_support_force_points'],'self_force_points':current['self_force_points']}
      phase='turn';error=wrap(yaw+math.pi/2-actualyaw)
      if abs(error)>.035:command[2]=float(np.clip(1.3*error,-.3,.3))
      quiet=quiet+1 if abs(error)<=.04 and stable else 0
      if quiet>=11:reason='turn_completed_and_stopped'
     elif mode=='goal_approach' and now>=2:
      phase='approach';error=wrap(yaw-actualyaw);delta=goal-pos[:2]
      if distance>.06:
       worldv=delta/max(distance,1e-9)*min(.15,max(.035,.7*distance));c,s=math.cos(actualyaw),math.sin(actualyaw);command[:2]=[c*worldv[0]+s*worldv[1],-s*worldv[0]+c*worldv[1]];command[2]=float(np.clip(1.3*error,-.2,.2))
      else:phase='brake'
      quiet=quiet+1 if distance<=.1 and stable else 0
      if quiet>=11:reason='goal_reached_and_stopped'
     elif mode=='goal_hold' and now>=5:reason='goal_hold_completed'
     current['phase']=phase
     samples.append({'t':now,'phase':phase,'position':pos.tolist(),'yaw_rad':actualyaw,'tilt_deg':tilt,'speed_m_s':speed,'angular_rad_s':angular,'held_joint_error_rad':err,'drift_m':drift,'goal_distance_m':distance,'command':command.tolist()})
     actuate(*command)
     if reason!='timeout':break
    world.step(render=False)
   record=dict(current);current=None
   final=samples[-1] if samples else {};max_tilt=max([v for v in [tilt]+[s['tilt_deg'] for s in samples] if np.isfinite(v)],default=0.);max_joint=max([v for v in [err]+[s['held_joint_error_rad'] for s in samples] if np.isfinite(v)],default=0.);badcontact=record['non_support_force_points']>0 or record['self_force_points']>0
   if mode=='start_hold_turn':completion=reason=='turn_completed_and_stopped' and hold_summary is not None and hold_summary['passed']
   elif mode=='goal_hold':completion=reason=='goal_hold_completed' and all(s['speed_m_s']<.03 and s['angular_rad_s']<.05 for s in samples if s['t']>=4) and max(s['drift_m'] for s in samples)<.05
   else:completion=reason=='goal_reached_and_stopped'
   passcheck=bool(completion and max_tilt<5 and max_joint<.05 and not badcontact and reseterror<1e-4 and resetjoint<1e-4)
   gaps=[gap(s['position'][:2],s['yaw_rad'],state) for s in samples[::10]]
   low_gaps=[gap(s['position'][:2],s['yaw_rad'],state+'_low') for s in samples[::10]]
   record.update(minimum_low_obstacle_projection_gap_m=min(low_gaps) if low_gaps else None,endpoint_low_obstacle_projection_gap_m=gap(xy,yaw,state+'_low'),low_obstacle_diagnostic_band_m=[.015,.12])
   needs_hard_reset=reason=='unstable'
   record.update(object_reset_audit=object_reset_audit,abort_state=abort_state,reset_strategy='Explicit audited object and robot poses after World.reset; full reset after instability')
   record.update(task=task['id'],mode=mode,state=state,passed=passcheck,reason=reason,requested_position_m=[*xy,.04],requested_yaw_rad=yaw,reset_position_error_m=reseterror,reset_joint_error_rad=resetjoint,initial_hold=hold_summary,approach=approach,maximum_tilt_deg=max_tilt,maximum_held_joint_error_rad=max_joint,final=final,minimum_sampled_projection_gap_m=min(gaps) if gaps else None,endpoint_projection_gap_m=gap(xy,yaw,state),full_rotation_projection_gap_m=min(gap(xy,yaw+t,state) for t in np.linspace(0,2*math.pi,73)),near_obstacle_under_5cm=bool(gaps and min(gaps)<.05),samples=samples,simulation_seconds=world.current_time-physics_start,wall_seconds=time.time()-startclock,physical_gpu=a.gpu,source_episode_sha256=hashlib.sha256((scene/'episodes.json').read_bytes()).hexdigest(),runner_sha256=code_sha,hard_reset=actual_hard_reset,negative_control=a.negative_control,scope='Exact standby robot; independent reset before each trial; no teleport during motion; native wheel drives. Local arrival uses a geometry-screened straight corridor, not a navigation policy. Clearance is a conservative 0.03m-grid/native-footprint projection estimate, contacts are actual PhysX.')
   dest.write_text(json.dumps(record,indent=2));print(task['id'],mode,passcheck,reason,'tilt',round(max_tilt,3),'contacts',record['non_support_force_points'],'gap',round(min(gaps),3) if gaps else None,flush=True)
finally:app.close()
