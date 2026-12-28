from extra import *
import bank
from v1_surface import bodies,V
from chair_mesh import fcl,mat,pose
from scipy.spatial.transform import Rotation
def localmesh(sid,center,radius):
 points=[];faces=[];count=0
 for owner,_,_,v,f in bodies(V/sid/'physics_only.usdc'):
  if np.any(v[:,:2].min(0)>center+radius) or np.any(v[:,:2].max(0)<center-radius):continue
  lo=v[f].min(axis=1);hi=v[f].max(axis=1)
  keep=(hi[:,2]>.015)&(lo[:,2]<1.81)&np.all(hi[:,:2]>center-radius,axis=1)&np.all(lo[:,:2]<center+radius,axis=1)
  if not keep.any():continue
  idx,inv=np.unique(f[keep].reshape(-1),return_inverse=True)
  p=v[idx]
  points.append(p)
  faces.append(inv.reshape(-1,3)+count);count+=len(idx)
  if np.all(p[:,:2].min(0)<center+.3) and np.all(p[:,:2].max(0)>center-.3):
   print('BODY',owner.split('/')[5:7],np.round(p.min(0),4),np.round(p.max(0),4),flush=True)
 if not len(points):return None
 v=np.ascontiguousarray(np.vstack(points),dtype='f8')
 f=np.ascontiguousarray(np.vstack(faces),dtype='i4')
 shape=fcl.BVHModel();shape.beginModel(len(v),len(f));shape.addSubModel(v,f);shape.endModel()
 return fcl.CollisionObject(shape)
def measure(obstacle,center,heading):
 model=bank.tools()[0];model.go(bank.O['standby'])
 base=mat(Rotation.from_euler('z',heading,degrees=True).as_matrix(),(*center,0.))
 vals=[]
 for k,s in model.mesh.items():
  s.goto(base@s.T)
  v=fcl.distance(s.fcl,obstacle,fcl.DistanceRequest(),fcl.DistanceResult())
  vals.append((round(v,5),k))
 return sorted(vals)[:4]
def check(tid,which):
 ctx,tr,hd,ori=load(tid)
 s,g,t,occ,free,kb,skill,extra=ctx
 a=np.array(t[which+'_position_m'][:2]);h=math.degrees(t['start_yaw_rad'])
 z=localmesh(tid[:3],a,.86)
 print(tid,a,h,measure(z,a,h),flush=True)
 return z
if __name__=='__main__':
 setup()
 for spec in sys.argv[1:]:
  k,what=spec.split(':');check(k,what)
