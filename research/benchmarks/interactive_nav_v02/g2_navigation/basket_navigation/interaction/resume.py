"""Recompute remaining actions after the previous verified release and handoff.
Use existing bk_staged.replan immediately at release. Call resume only after leaving
the basket and reaching that stage's exit endpoint, with actual base x, y, yaw.
"""
import sys,json,math,numpy as np,traceback
from pathlib import Path
from relay import (read,sha,setup,R,ROOT,C,search,update,loadtask,output,emit,head,
                   replan,connect,plain,seed)
def verify(path,index):
 root=Path(path);meta=read(root/'summary.json')
 h=next(s for s in meta['stages']if s['index']==index)
 src=root/('stage%d'%index)
 assert sha(src/'plan.json')==h['plan_sha']
 p=read(src/'plan.json')
 assert p['task']==meta['task'] and p['key']==h['key'] and not p['physical_execution_authorized']
 assert p['release']==C and p['grid']==sha(src/'layers.npz')
 assert p['motion']==h['motion_sha']==sha(ROOT/h['motion'])
 assert p['triangle_screen']==h['fk_sha']==sha(ROOT/h['fk'])
 assert p['estimate']==sha(R/p['source'])
 return p,meta
def resume(bundle,index,post,xy,yaw_rad,dst,budget=18):
 setup();bundle=Path(bundle);dst=Path(dst)
 p,meta=verify(bundle,index)
 t=loadtask(meta['task'],meta['source'])
 assert t['obs_sha']==p['estimate'] and t['decision']==p['decision'] and t['task']==meta['original_request']
 if (bundle/'completed.json').exists():history=read(bundle/'completed.json')
 else:history=[]
 assert len(history)==index and t['stages'][index]['key']==p['key']
 if not post.get('accepted') or post['estimate']['asset']!='basket_woven':raise ValueError('Unaccepted post-release depth')
 if math.dist(p['goal'],xy[:2])>.055 or abs(head(math.degrees(yaw_rad)-p.get('exit_heading_deg',p['base_yaw_deg'])))>2:raise ValueError('Handoff pose has not been reached')
 if math.dist(p['landing'],post['estimate']['xy'])>.07:raise ValueError('Post measurement outside admissible range')
 history.append(dict(key=p['key'],index=index,post=post,base_xy=xy[:2],base_yaw_rad=yaw_rad,plan=sha(bundle/('stage%d'%index)/'plan.json')))
 obs=t['obs']
 for a,stage in enumerate(history):
  assert t['stages'][a]['key']==stage['key'] and stage['post']['accepted']
  q=stage['post']['estimate'];obs=update(obs,stage['key'],q['xy'],q['yaw'])
 if len(history)==len(t['stages']):
  if not connect(t,obs):raise ValueError('Released configuration no longer connects endpoints')
  return dict(status='connected',task=t['task']['id'],observations=len(history))
 t["secondary"]=p.get("secondary",False)
 t["method"]=p.get("method","standard")
 pref={u['index']:u for u in meta['stages']}
 preferred=[pref.get(j) for j in range(len(t['stages']))]
 steps=search(t,obs,np.array(xy[:2]),yaw_rad,index+1,[budget],preferred,p['additional_cells'],2)
 if not steps:raise ValueError('No remaining path after measured release')
 output(t,steps,dst,index+1);emit(dst/'completed.json',history)
 return dict(status='replanned',next_stage=index+1,task=t['task']['id'],observations=len(history),path=str(dst))
def trial(bundle,dst,shift=0.):
 setup();meta=read(bundle/'summary.json');tid=meta['task']
 count=len(meta['stages']);root=bundle
 for index in range(count):
  p,meta=verify(root,index);hd=math.radians(p['base_yaw_deg'])
  xy=np.array(p['landing'])+shift*np.array([-math.sin(hd),math.cos(hd)])
  # Synthetic perturbation for CPU verification only; never published to simulation.
  post=dict(accepted=True,source='synthetic perturbation / CPU unit test only',estimate=dict(xy=xy.tolist(),asset='basket_woven',yaw=p['object_yaw_deg']+shift*100))
  back=replan(p,root/('stage%d'%index)/'layers.npz',post,p['drop'])
  assert back['found'],back
  goal=np.array(p['goal']);sub=dst/(tid+'-after%d'%index)
  ans=resume(root,index,post,goal.tolist(),hd,sub)
  root=sub
  print('CPU',tid,index,shift,ans['status'],flush=True)
 return ans
if __name__=='__main__':
 if sys.argv[1]=='--test':
  d=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
  for b in sorted(d.glob('S??-T??')):
   try:trial(b,out,float(sys.argv[4]))
   except Exception:print('TEST_FAIL',b.name,flush=True);traceback.print_exc()
 else:
  bundle,index,post,x,y,h,dst=sys.argv[1:]
  print(resume(Path(bundle),int(index),read(Path(post)),[float(x),float(y)],float(h),Path(dst)))

