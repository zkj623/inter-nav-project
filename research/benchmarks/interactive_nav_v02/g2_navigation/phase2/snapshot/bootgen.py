from pathlib import Path
import os
src=Path(os.environ['G'],'run_g2_holonomic.py').read_text()
s=src.split(' for step in range(120*')[0]
s=s.replace(' world.reset();query=', ''' from omni.isaac.core.prims import RigidPrim
 basketpath='/World/Objects/O03'
 ap=PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(basketpath));ap.CreateSolverPositionIterationCountAttr(32);ap.CreateSolverVelocityIterationCountAttr(8)
 baskets=[world.scene.add(RigidPrim('/World/Objects/O0'+str(i),name='basket'+str(i))) for i in range(1,4)]
 obj=baskets[2]
 world.reset();query=''')
s+="""
 from gravity_compensation import GravityCompensation
 gravitymodel=GravityCompensation()
 plan=json.load(open(Path(os.environ['G']).parent/'basket_test/grasp_seed.json'))['plan']
 origq=q.copy()
 HOME=Path(os.environ['H'])
 def tune():
  for i,n in enumerate(names):
   if 'gripper' in n and not k.by_name[n]['mimic']:kp[i]=20;kd[i]=1
   if 'body_joint' in n:k.by_name[n]['effort']=1e7
  robot.get_articulation_controller().set_gains(kps=kp,kds=kd)
  robot._articulation_view.set_max_efforts(np.array([[0 if k.by_name[n]['mimic'] else k.by_name[n]['effort'] for n in names]]))
 tune()
 print('READY',robot.get_world_pose(),obj.get_world_pose(),flush=True)
 for seq in range(1,9):
  code=HOME/('trial%d.py'%seq)
  for _ in range(1200):
   if code.exists() or (HOME/'finish').exists():break
   time.sleep(1)
  if not code.exists():break
  if seq>1:
   world.reset();tune()
  sub=OUT/('trial%d'%seq);sub.mkdir()
  q=origq.copy();contacts.clear();self_contacts.clear();step=0
  try:exec(compile(code.read_text(),str(code),'exec'),globals())
  except Exception:traceback.print_exc()
  print('DONE',seq,flush=True)
  (sub/'done').write_text('done')
except Exception:
 traceback.print_exc()
finally:app.close()
"""
Path(os.environ['H'],'boot.py').write_text(s)
