def vector(d):
 return np.array([d.get(n,0) for n in names],dtype=float)
def segment(d,sec,label):
 global q,intent
 intent=label
 a=q.copy(); b=vector(d) if isinstance(d,dict) else d
 ids=[i for i in active if i not in steers]
 nsteps=max(int(sec*120),int(max(1.875*120*abs(b[i]-a[i])/max(.01,k.by_name[names[i]]['velocity']) for i in ids))+1)
 for i in range(nsteps):
  f=(i+1)/nsteps
  q=a+(b-a)*(f**3*(10-15*f+6*f*f))
  tick(arm=True)
 print('JOINT',label,'error',max((abs(q[j]-robot.get_joint_positions()[j]),names[j]) for j in ids),flush=True)
def retarget(nominal,old):
 actual=dict(zip(names,robot.get_joint_positions()))
 base=mat(*robot.get_world_pose())
 desired=k.fk(nominal,refbase)
 corrected=old.copy();tcp=np.array(plan['tcp'])
 for side in ('l','r'):
  target=desired[f'arm_{side}_end_link']@tcp
  solution,pe,re=k.solve(side,target,actual,base,tcp)
  if pe>.005 or re>.05:raise RuntimeError('IK out of reach: '+str((pe,re)))
  for n,v in solution.items():
   if f'arm_{side}_joint' in n:corrected[n]=v
 return corrected
def forces():
 sums={'l':0.,'r':0.}
 st=world.current_time_step_index
 for ev in reversed(contacts):
  if ev['step']<st-12:break
  pair=ev['actor0']+' '+ev['actor1']
  if basketpath in pair:
   for side in sums:
    if 'gripper_'+side in pair:sums[side]+=ev['maximum_impulse_ns']*10
 return sums
def show():
 print('CHECK',summarize(),'hand N',forces(),flush=True)
def targetbase():
 ob,oq=obj.get_world_pose()
 theta=wrap(angle(oq)-math.pi/2)
 base=mat([0,0,.04],[math.cos(theta/2),0,0,math.sin(theta/2)])
 base[:2,3]=ob[:2]-base[:2,:2]@np.array(plan['object_position'][:2])
 return base
refbase=targetbase()
print('SEED',refbase,flush=True)
segment(plan['q_start'],4.,'unfold')
idle('unfold_check',.6)
show()
segment(plan['q_pre'],12.,'descent')
idle('descent_hold',2.)
show()
refbase=targetbase()
segment(retarget(plan['q_pre'],plan['q_pre']),1.,'align')
segment(retarget(plan['q_grasp'],plan['q_grasp']),3.,'approach')
show()
closed=retarget(plan['q_close'],plan['q_close'])
segment(closed,2.,'close')
for j in range(3):
 show()
 closed=retarget(plan['q_close'],closed)
 segment(closed,1.,'contact_refine')
show()
save()
if min(forces().values())<=.2:runpart('retry'+str(seq))
for j,lift in enumerate(plan['q_lift']):
 for iteration in range(2):
  closed=retarget(lift,closed)
  segment(closed,.5,'lift'+str(j))
 show()
idle('hold',3.)
show()
if min([r['basket'][2] for r in trace if r['phase']=='hold'])<.12:raise RuntimeError('hold not achieved')
runpart('carry'+str(seq))
