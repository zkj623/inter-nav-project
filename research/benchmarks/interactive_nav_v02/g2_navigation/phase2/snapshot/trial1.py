import math, json
trace=[]
intent='initialize'
effort=np.array([0 if k.by_name[n]['mimic'] else k.by_name[n]['effort'] for n in names])
def rot(qu):return Rotation.from_quat(np.r_[qu[1:],qu[0]])
def mat(p,qu):
 m=np.eye(4);m[:3,:3]=rot(qu).as_matrix();m[:3,3]=p;return m
def angle(qu):return float(rot(qu).as_euler('xyz')[2])
def current():
 p,r=robot.get_world_pose()
 return np.array([*p[:2],angle(r)])
def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def summarize():
 return dict(phase=intent,t=step/120,base=current().tolist(),basket=obj.get_world_pose()[0].tolist(),goal_m=float(np.linalg.norm(current()[:2]-goal)),tilt_deg=float(math.degrees(math.acos(np.clip(rot(robot.get_world_pose()[1]).as_matrix()[2,2],-1,1)))),speed=float(np.linalg.norm(robot.get_linear_velocity())),angular=float(np.linalg.norm(robot.get_angular_velocity())))
def tick(cmd=(0.,0.,0.),arm=False):
 global step
 if step%4==0:
  signed=gravitymodel.torques(dict(zip(names,robot.get_joint_positions())),mat(*robot.get_world_pose()))
  comp=np.clip(np.array([signed.get(n,0.) for n in names]),-effort,effort)
  robot._articulation_view.set_max_efforts((effort-np.abs(comp))[None,:])
  robot._articulation_view.set_joint_efforts(comp[None,:])
 if step%4==0 or arm:actuate(*cmd)
 world.step(render=False)
 step+=1
 if step%12==0:
  r=summarize();trace.append(r)
  if step%120==0:
   (sub/'status.json').write_text(json.dumps(r))
   print('STATE',r['phase'],r['t'],np.round(r['base'],4),np.round(r['basket'],4),round(r['goal_m'],3),len(self_contacts),flush=True)
  if not np.isfinite(r['base']).all() or r['tilt_deg']>12:raise RuntimeError('robot instability')
  if (sub/'STOP').exists():raise RuntimeError('diagnostic stop')
def idle(label,seconds):
 global intent
 intent=label
 for _ in range(int(seconds*120)):tick()
def drive(label,xy,yaw,vmax=.27,wmax=.55,tol=.025,wtol=.025,limit=16):
 global intent
 intent=label
 for _ in range(limit*30):
  p=current();dx,dy=xy-p[:2];c,s=math.cos(p[2]),math.sin(p[2])
  d=np.hypot(dx,dy);a=wrap(yaw-p[2])
  if d<tol and abs(a)<wtol:break
  gain=0 if d<tol*.4 else min(1.8,vmax/max(.00001,d))
  w=np.clip(2.1*a,-wmax,wmax) if abs(a)>wtol*.5 else 0
  for _ in range(4):tick((gain*(c*dx+s*dy),gain*(-s*dx+c*dy),float(w)))
 else:raise RuntimeError('base timeout '+label+' '+str(current()))
 idle(label+'_settle',.4)
 print('REACHED',label,current(),flush=True)
def save():
 (sub/'trajectory.json').write_text(json.dumps(trace))
 (sub/'contacts.json').write_text(json.dumps(contacts))
 (sub/'self-contacts.json').write_text(json.dumps(self_contacts))
 (sub/'last.json').write_text(json.dumps(summarize(),indent=2))
def runpart(name):
 save()
 path=HOME/(name+'.py')
 for _ in range(600):
  if path.exists():break
  if (sub/'STOP').exists():raise RuntimeError('stopped')
  time.sleep(1)
 exec(compile(path.read_text(),str(path),'exec'),globals())
try:
 print('BEFORE',summarize(),flush=True)
 idle('settle',2)
 drive('navigate_to_turn',[-.93,-2.12],-math.pi/2)
 drive('turn',[-.93,-2.12],0)
 drive('dock',[-.76248,-2.22],0,vmax=.085,tol=.002,wtol=.003,limit=10)
 idle('dock_hold',1.)
 runpart('grasp'+str(seq))
finally:save()
