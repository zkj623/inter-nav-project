import numpy as np
import json,math,sys
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from types import SimpleNamespace
from pathlib import Path
APP=Path(__file__).resolve().parent
R=APP.parents[1]/'results'
sys.path.insert(0,str(R/'grasp_white01'))
from g2_kinematics import Kinematics,transform
K=Kinematics(R/'grasp_white01/generated/g2_crs_omnipicker.urdf')
O=json.loads((R/'bkseed02/motion.json').read_text())
B=transform([0,0,.04])
OBJ=np.array([.582480499319254,.0,.002])
def Rz(deg):return Rot.from_euler('z',deg,degrees=True).as_matrix()
def Rx(a):return Rot.from_euler('x',a).as_matrix()
def Ry(a):return Rot.from_euler('y',a).as_matrix()
armnames={s:[j['name']for j in K.joints if ('arm_'+s+'_joint') in j['name']and j['kind']!='fixed']for s in 'lr'}
bodynames=[f'idx0{i}_body_joint{i}' for i in range(1,6)]
lookup={j['child']:j for j in K.joints}
def arm_ik(ref,q,t,s,x0=None):
 names=armnames[s]
 link=f'arm_{s}_link7'
 assert len(names)==7
 lower=np.array([K.by_name[n]['lower']for n in names])+.001
 upper=np.array([K.by_name[n]['upper']for n in names])-.001
 old=np.array([ref[n]for n in names])
 start=old if x0 is None else x0
 chain=[]
 u=link
 for j in names[::-1]:
  assert lookup[u]['name']==j
  chain.append(lookup[u]['origin']);u=lookup[u]['parent']
 chain=chain[::-1]
 parent=K.fk(q,B)[u]
 memory=[None,None,None]
 def compute(x):
  if memory[0]is not None and np.array_equal(x,memory[0]):return memory[1],memory[2]
  T=parent;axes=np.zeros((7,3));centres=np.zeros((7,3))
  mats=np.broadcast_to(np.eye(4),(7,4,4)).copy()
  mats[:,0,0]=mats[:,1,1]=np.cos(x)
  mats[:,1,0]=np.sin(x);mats[:,0,1]=-mats[:,1,0]
  L=np.matmul(chain,mats)
  for i,m in enumerate(L):
   T=T@m;axes[i]=T[:3,2];centres[i]=T[:3,3]
  R=T[:3,:3];E=R-t[:3,:3];dp=T[:3,3]-t[:3,3]
  dx=np.cross(axes,T[:3,3]-centres)
  dr=np.cross(axes[:,None,:],R.T[None,:,:])
  p=.0018
  f=np.r_[dp*5.,E.T.ravel()/np.sqrt(2),p*(x-old)]
  J=np.vstack([dx.T*5.,dr.reshape(7,9).T/np.sqrt(2),np.eye(7)*p])
  memory[:]=[x.copy(),f,J];return f,J
 res=least_squares(lambda v:compute(v)[0],np.clip(start,lower,upper),jac=lambda v:compute(v)[1],bounds=(lower,upper),max_nfev=75,ftol=1e-7,gtol=1.e-7,xtol=1e-7)
 q.update(dict(zip(names,res.x)))
 actual=K.fk(q,B)[link]
 pe=np.linalg.norm(actual[:3,3]-t[:3,3])*1000.
 re=np.linalg.norm(Rot.from_matrix(actual[:3,:3].T@t[:3,:3]).as_rotvec())*180/np.pi
 return res.x,pe,re
def solve(theta,bodyyaw=0.,dist=.582480499319254,side=0.,alpha=0.,roll=0.,pitch=0.,step=1):
 Rw=Rz(theta)
 obj=np.array([dist,side,.002])
 acts={};errors=[];last={'l':None,'r':None}
 for n,ref in [('pre',O['pre']),('touch',O['touch']),*[(str(j),v)for j,v in enumerate(O['lift']) if j%step==0 or j==7]]:
  q=ref.copy()
  q[bodynames[4]]=math.radians(bodyyaw)
  q[bodynames[3]]=math.radians(roll)
  q[bodynames[2]]+=math.radians(pitch)
  targets=K.fk(ref,B)
  for s in 'lr':
   t=targets[f'arm_{s}_link7'].copy()
   t[:3,3]=obj+Rw@(t[:3,3]-OBJ);t[:3,:3]=Rw@t[:3,:3]
   x,pe,re=arm_ik(ref,q,t,s,last[s])
   last[s]=x;errors.append((pe,re,s,n))
   if pe>.35 or re>.15:return None,max(errors)
  acts[n]=q
 if step>1:return {'pre':acts['pre'],'touch':acts['touch'],'high':acts['7']},max(errors)
 close=acts['touch'].copy()
 close.update({a:b for a,b in O['close'].items() if 'gripper' in a})
 a=O['open'].copy()
 a.update({k:v for k,v in acts['pre'].items() if 'arm_'in k})
 # Camera scans are made in this straightened posture. Upper torso
 # remains aligned with camera and basket until lean begins.
 return dict(standby=O['standby'],open=a,pre=acts['pre'],touch=acts['touch'],close=close,lift=[acts[str(i)] for i in range(8)]),max(errors)
if __name__=='__main__':
 print(armnames)
 for theta in [-10,10,20,-20,30,-30,40,-40,45,-45,55,-55,65,-65,75,-75,90,-90]:
  result=[]
  for body in [0,.25*theta,.5*theta,.75*theta,theta]:
   a,e=solve(theta,body,step=7)
   if a:result.append((body,round(e[0],5)))
  print(theta,result,e,flush=True)

