import numpy as np,sys
from pathlib import Path
from bk_staged import *
from bk_paths import unpack
from staging import overlap
APP=Path(__file__).resolve().parent
def get(tag):
 rec=read(ROOT/('logs/'+tag+'.json'))
 req,obs,base,wall,mesh,pose=unpack(R/('obs'+tag),'first')
 tid=rec['task'];k=rec['track'];t=next(q for q in req['tasks']if q['id']==tid)
 s=scene(req,obs,base,mesh)
 eng=Transfer(tid[:3],s,obs['tracks'])
 idx=next(i for i,v in enumerate(s.items)if v.key==k)
 occ,free=eng.context((),idx)
 bank=dict(np.load(R/'bkseed02'/'envelope.npz'))
 skill=read(B/'basket_test/grasp_seed.json')['plan']
 ctx=(s,s.origin,t,occ,free,bank,skill,2)
 return ctx,obs['tracks'][k],eng
def report(tag):
 ctx,tr,eng=get(tag);s,g,req,occ,free,bank,skill,extra=ctx
 c=np.array(tr['xy']);theta=tr['yaw'];asset=tr['asset']
 print(tag,'yaw',round(theta),flush=True)
 gap=ndi.distance_transform_edt(free)
 def verdict(h):
  stow,arc,arms,high=[rotate(bank[k],h)for k in ('rest','lean','open','high')]
  d=rot(h)[:,0];offset=rot(h)@np.asarray(skill['object_position'][:2])
  pick=c-offset;approach=pick-d*.18
  loaded=loaded_envelope(high,offset,theta)
  p=s.cell(pick);b=s.cell(approach)
  return ['%4d'%h,np.round(pick,2),'pick',int(free[p]),'%.2f'%(gap[p]*.03),overlap(occ,arc,p),overlap(occ,loaded,p),'ap',int(free[b]),'%.2f'%(gap[b]*.03),overlap(occ,arms,b)]
 for h in [head(theta-90),head(theta+90)]:print(*verdict(h),flush=True)
 plausible=[]
 for h in range(-180,180,5):
  a=verdict(h)
  if a[3] and a[8] and not sum(a[5]+a[6]+a[10]):plausible.append(h)
 print('yaw options before IK',plausible,flush=True)
if __name__=='__main__':
 setup()
 for tag in [v['tag'] for v in read(ROOT/'cases.json')]:report(tag)

