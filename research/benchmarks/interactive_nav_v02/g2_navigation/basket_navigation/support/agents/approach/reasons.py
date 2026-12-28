from expand import *
from collections import Counter
import bk_staged as st
def load(tid,seed='',orient='primary'):
 suffix=next(p.name[6:]for p in sorted(R.glob('bkpath'+tid[:3]+'*')) if 'cpu' not in p.name)
 paths=R/('bkpath'+suffix);obs=R/('bkid'+suffix)
 main=read(paths/'summary.json')
 req,instances,base,wall,mesh,pose=unpack(obs,main['policy'])
 fid='robust/'+tid+'.json';label=read(paths/fid)
 task=next(x for x in req['tasks']if x['id']==tid)
 s=scene(req,instances,base,mesh);g=s.origin
 eng=Transfer(tid[:3],s,instances['tracks'])
 key=label['sets']['guard'][0][0]
 tr=instances['tracks'][key];theta=tr['yaw'];c=np.array(tr['xy'])
 j=next(i for i,x in enumerate(s.items)if x.key==key)
 occ,free=eng.context((),j)
 if seed:
  folder=next((APP/'seeds').glob(seed+'*'));bank,skill=loadseed(folder.name)
 else:
  bank=dict(np.load(R/'bkseed02/envelope.npz'));skill=read(B/'basket_test/grasp_seed.json')['plan']
 hd=head(theta-skill['object_yaw_deg']+(180 if orient[0]=='o' else 0))
 return (s,g,task,occ,free,bank,skill,2),tr,hd,orient
def stage(ctx,tr,h,orient):
 s,g,req,occ,free,bank,skill,extra=ctx
 c=np.array(tr['xy']);theta=tr['yaw'];asset=tr['asset']
 start=np.array(req['start_position_m'][:2]);goal=np.array(req['goal_position_m'][:2])
 yaw=math.degrees(req['start_yaw_rad'])
 d=rot(h)[:,0];off=rot(h)@np.asarray(skill['object_position'][:2]);pick=c-off;approach=pick-d*.18
 first=rotate(bank['rest'],yaw);stow=rotate(bank['rest'],h)
 turn=np.zeros_like(stow)
 diff=head(h-yaw)
 for a in np.linspace(yaw,yaw+diff,1+max(2,int(abs(diff)/3))):turn|=rotate(bank['rest'],a)
 arc=rotate(bank['lean'],h);fold=rotate(bank['fold'],h);arms=rotate(bank['open'],h)
 loaded=loaded_envelope(rotate(bank['high'],h),off,theta)
 def free_for(m):return free&~dilated(occ,m)
 def raw(m):return stamp(free_for(m),masks(theta,[m],1,0.)[0],g,c)
 initial=raw(first);rotate_room=raw(turn)
 seeds=stow,arms,fold
 room=[free_for(v)for v in seeds]
 wide,opened,expand=room
 initial_masks=masks(theta,seeds,1,0.)
 ingress,open_area,bays=[stamp(w,k,g,c)for w,k in zip(room,initial_masks)]
 carry=free_for(loaded);reach=free_for(arc)
 a=s.cell(start);b=s.cell(approach);p=s.cell(pick);final=s.cell(goal)
 start_zone=component(initial,a);from_arm=component(open_area,b);common=start_zone&rotate_room
 labels=cv2.connectedComponents(ingress.astype('u1'),connectivity=4)[1]
 reachable=np.isin(labels,np.unique(labels[common]))&ingress
 print('BAY',req['id'],round(h),skill['object_yaw_deg'],np.round(pick,3),np.round(goal,3),[(n,v.sum())for n,v in zip('IRANBS', [start_zone,reachable,from_arm,reachable&from_arm,reachable&from_arm&bays,reachable&from_arm&expand])],flush=True)
 body=component(carry,p);guard=masks(theta,seeds,extra,7.)
 candidates=np.argwhere(body&reach&wide);step=(candidates-np.array(p))[:,::-1]*P
 cost=np.linalg.norm(step,axis=1)
 keep=(cost>=.15)&(cost<=3.)
 step=step[keep];cost=cost[keep]
 n=Counter();examples={};n['count']=len(step)
 def test(delta):
  drop=pick+delta;landing=c+delta;back=approach+delta
  if not (0<=s.cell(landing)[0]<wide.shape[0]):return 'off'
  if not body[s.cell(drop)] or not reach[s.cell(drop)]:return 'drop'
  direct=valid(carry,line(g,pick,delta))
  depart=stamp(wide,guard[0],g,landing)
  if not depart[a] or not depart[final]:return 'endpoints'
  if not component(depart,final)[a]:return 'notlinked'
  op=stamp(opened,guard[1],g,landing)
  u=s.cell(back);fm=stamp(expand,guard[2],g,landing)
  if not (op[u] and wide[u]):return 'back'
  if not valid(opened,line(g,drop,back-drop)):return 'line'
  if not np.any(component(op,u)&component(depart,final)&fm):return 'fold'
  return 'direct' if direct else 'bent'
 for i in np.argsort(cost):
  result=test(step[i]);kind='near' if cost[i]<=1.65 else 'far'
  n[kind+'_'+result]+=1
  if result not in examples:examples[result]=np.round(c+step[i],3).tolist()
 print('REASONS',req['id'],n,examples,flush=True)
if __name__=='__main__':
 setup()
 for arg in sys.argv[1:]:
  parts=arg.split(':');stage(*load(*parts))

