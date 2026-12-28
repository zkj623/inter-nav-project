from skew import *
from review import APP,get
from bk_staged import setup,read,sha,emit,table,MODEL,R,ROOT,C,B
from bk_seedwide import curve,sequences
from chair_mesh import fcl
from wrist_bound import GravityCompensation
from v1_s10_shape import outline
import chair_mesh,traceback
from functools import lru_cache
@lru_cache(None)
def tools():
 chair_mesh.folded=lambda:O['standby']
 grav=GravityCompensation()
 chair_mesh.K=lambda:SimpleNamespace(g=grav)
 model=chair_mesh.Review()
 assert len(model.mesh)==39
 basket=chair_mesh.Surface(MODEL/'object_assets/basket_woven.npz')
 return model,basket,grav
def prep(theta,body,dist=OBJ[0],lat=0.,op=0,roll=0.,pitch=0.):
 a,e=solve(theta,body,dist,lat,roll=roll,pitch=pitch)
 if not a:raise ValueError(('IK',e))
 obj=np.array([dist,lat,.002]);A=Rz(theta+90)
 if op==1:a['open']=O['open']
 if op==2:a['open'][bodynames[4]]=np.radians(body)
 return a,e,obj,A
def name(theta,body,dist=OBJ[0],lat=0.,op=0,roll=0.,pitch=0.):
 def k(n):return ('m'if n<0 else 'p')+str(round(abs(n)))
 return 'y'+k(theta)+'w'+k(body)+'x'+k(1000*dist)+'l'+k(1000*lat)+'o'+str(op)+'r'+k(roll)+'b'+k(pitch)
def evaluate(config,root,short=False):
 theta=config[0];key=name(*config);dst=root/key
 if (dst/'summary.json').exists():return 'exists'
 a,e,obj,A=prep(*config)
 model,basket,grav=tools()
 phases=sequences(*[a[x]for x in ('standby','open','pre','touch','close','lift')])[:-1]
 # Sample the entire closed chain, including distal fingers and actual
 # lowering path. Lifted mesh follows the seed's eight vertical increments.
 imgs={k:np.zeros((4,129,129),np.uint8) for k in ('rest','open','fold','lean','high')}
 maskheight=read(R/'sweeps01/library.json')['limits']
 records=[];stats=[]
 for phase,keys,count in phases:
  if short:count=min(count,15)
  fun=curve(keys)
  me=0.;maxarm=0.;peak=0.;both=0;near=10.;contacts=0
  for j,u in enumerate(np.linspace(0.,1.,count)):
   q=fun(u);model.go(q)
   hits=model.self_hits()
   if hits:raise ValueError(('self',phase,j,hits[0]))
   if not short:
    links={k:o.vertices()for k,o in model.mesh.items()}
    outline(imgs['fold'if phase=='unfold' else 'lean'],links,maskheight,0.)
    if phase=='unfold' and j==0:outline(imgs['rest'],links,maskheight,0.)
    if phase=='unfold' and j==count-1:outline(imgs['open'],links,maskheight,0.)
    if phase=='lift' and j==count-1:outline(imgs['high'],links,maskheight,0.)
    tau=grav.torques(q,np.eye(4))
    maxarm=max(maxarm,max(abs(tau[n])/K.by_name[n]['effort'] for n in tau if 'arm_'in n))
    peak=max(peak,max(abs(tau[n]) for n in tau if 'body_'in n))
    me=max(me,max(max(q[k]-K.by_name[k]['upper'],K.by_name[k]['lower']-q[k])for k in q if 'arm_'in k or 'body_'in k))
   xyz=obj.copy()
   if phase=='lift':xyz[2]+=.2*u
   T=np.eye(4);T[:3,:3]=A;T[:3,3]=xyz;basket.goto(T)
   pads=set()
   for link,m in model.mesh.items():
    if np.any(m.lo>basket.hi+.05) or np.any(m.hi<basket.lo-.05):continue
    ispad='gripper_'in link and link.endswith('_link4')
    if m.hits(basket):
     if not ispad:raise ValueError(('collision',phase,j,link))
     if phase in ('lean','unfold'):raise ValueError(('early finger',phase,j,link))
     pads.add(link.split('_')[1])
    elif not ispad:
     near=min(near,fcl.distance(m.fcl,basket.fcl,fcl.DistanceRequest(),fcl.DistanceResult()))
   contacts+=int(bool(pads));both+=int(len(pads)==2)
   if phase in ('lean','unfold') and near<.010:raise ValueError(('clearance',phase,j,near))
  if phase=='close' and both==0:raise ValueError(('missing pinch',phase))
  if me>1e-5 or maxarm>=1.:raise ValueError(('limits',me,maxarm))
  records.append(dict(phase=phase,angle=theta+90,steps=count,other=0,both=both,contact=contacts,min_other_mm=near*1000.))
  stats.append(dict(phase=phase,steps=count,self_samples=0,torso_Nm=peak,arm_fraction=maxarm,limit_excess=me))
 if short:return 'coarse'
 dst.mkdir(parents=True,exist_ok=True);emit(dst/'motion.json',a);np.savez_compressed(dst/'envelope.npz',**imgs)
 p=read(R/'bkseed02/summary.json')
 check=dict(commit=C,profile=records,mesh=sha(MODEL/'object_assets/basket_woven.npz'),seed=sha(dst/'motion.json'),code=sha(Path(__file__)),physical_execution_authorized=False)
 emit(dst/'fk.json',check)
 emit(dst/'skill.json',dict(asset='basket_woven',object_position=obj.tolist(),object_yaw_deg=90+theta,template_offset_deg=theta))
 emit(dst/'summary.json',dict(commit=C,origin=p['origin'],source_seed=sha(R/'bkseed02/motion.json'),config=config,code=sha(Path(__file__)),solver=sha(APP/'skew.py'),standby=p['standby'],gravity=p['gravity'],files={f.name:sha(f)for f in dst.iterdir()},phases=stats,physical_execution_authorized=False,max_ik_error_mm=e[0],scope='Offline IK adaptation with fixed torso gain mode. Sampled self collision and intended orientation mesh tests. No command or permission for hardware.'))
 return (key,[(r['phase'],round(r['min_other_mm'],2),r['both']) for r in records])
if __name__=='__main__':
 setup()
 root=APP/'seeds';root.mkdir(exist_ok=True)
 for theta in map(int,sys.argv[1:]):
  for ratio in [0.,.5,.25,.75,1.]:
   c=(theta,round(theta*ratio))
   try:
    evaluate(c,root,True)
    print('PASS',c,evaluate(c,root),flush=True)
    break
   except ValueError as e:print('FAIL',c,e,flush=True)

