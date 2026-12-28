from review import *
from bk_staged import try_one
from functools import lru_cache
import traceback,sys,time
@lru_cache(36)
def loadseed(name):
 p=APP/'seeds'/name
 return (dict(np.load(p/'envelope.npz')),read(p/'skill.json'))
def trial(obs,paths,tid,dst,seeds,extras=2):
 main=read(paths/'summary.json');assert main['source_hash']==sha(obs/'summary.json') and main['scene']==tid[:3]
 req,instances,base,wall,mesh,pose=unpack(obs,main['policy'])
 assert pose and sha(pose)==main['obs'] and instances['complete']
 fid='robust/'+tid+'.json';assert sha(paths/fid)==main['decisions'][fid]
 label=read(paths/fid)
 task=next(x for x in req['tasks']if x['id']==tid)
 choices=label['sets']['guard']
 if not (choices and all(len(q)==1 for q in choices)):return None
 s=scene(req,instances,base,mesh);g=s.origin
 eng=Transfer(tid[:3],s,instances['tracks'])
 a=s.cell(task['start_position_m']);goal=s.cell(task['goal_position_m'])
 for key, in choices:
  tr=instances['tracks'][key];theta=tr['yaw'];c=np.array(tr['xy'])
  j=next(i for i,x in enumerate(s.items)if x.key==key)
  occ,free=eng.context((),j)
  if not free[a] or not free[goal]:print('EARLY',tid,'endpoint',int(free[a]),int(free[goal]),flush=True);continue
  if tr['pair_spread_mm']>20 or tr['status']=='rescan':continue
  start=rotate(loadseed(seeds[0])[0]['rest'],math.degrees(task['start_yaw_rad']))
  if any(overlap(occ,start,a)):print('EARLY',tid,'initial',flush=True);continue
  picks=[]
  for i,seed in enumerate(seeds):
   bank,skill=loadseed(seed)
   for tag,flip in [('primary',0.),('opposite_hypothesis',180.)]:
    hd=head(theta-skill['object_yaw_deg']+flip);d=rot(hd)[:,0];offset=rot(hd)@np.asarray(skill['object_position'][:2])
    pick=c-offset;stand=pick-d*.18;p=s.cell(pick);b=s.cell(stand)
    if not (free[p] and free[b]):continue
    arms=rotate(bank['open'],hd);stow=rotate(bank['rest'],hd)
    if any(overlap(occ,arms,b)) or any(overlap(occ,arms,p)) or any(overlap(occ,stow,goal)):continue
    if any(overlap(occ,rotate(bank['lean'],hd),p)):continue
    if any(overlap(occ,loaded_envelope(rotate(bank['high'],hd),offset,theta),p)):continue
    priority=math.dist(stand,task['start_position_m'][:2])+.24*i+.1*int(flip>0)
    picks.append((priority,seed,tag,hd))
  print('SHORT',tid,len(picks),flush=True)
  for _,seed,tag,hd in sorted(picks):
   bank,skill=loadseed(seed)
   ctx=(s,g,task,occ,free,bank,skill,extras)
   try:diag,case=try_one(ctx,tr,hd,tag)
   except Exception:traceback.print_exc();continue
   if not case:
    print('MISS',tid,seed,tag,hd,tuple(diag[x]for x in ('turn','bay','tested')),flush=True);continue
   plan,layers=case
   dst.mkdir(exist_ok=True,parents=True)
   np.savez_compressed(dst/'layers.npz',**layers);emit(dst/'plan.json',plan)
   info=dict(task=tid,key=key,seed=seed,tag=tag,diag=diag,source=obs.name,paths=paths.name,dist=plan['distance_m'])
   emit(dst/'summary.json',info)
   print('PASS',tid,seed,tag,hd,diag['exits'],flush=True)
   return info
 return None
if __name__=='__main__':
 setup();dest=APP/'normal'
 seeds=[]
 for prefix in 'ym15wp0 yp20wp0 ym20wp0 yp30wp0 ym30wp0 yp45wp0 ym45wp0 yp40wp0 ym40wp0 yp60wp15 yp75wp24 ym75wm35 yp90wp24 ym90wm35'.split():
  seeds+=sorted(p.name for p in (APP/'seeds').glob(prefix+'*'))
 for paths in sorted(R.glob('bkpathS*')):
  suffix=paths.name[6:];obs=R/('bkid'+suffix)
  if len(sys.argv)>1 and suffix[:3] not in sys.argv[1:]:continue
  for i in range(1,9):
   tid=suffix[:3]+'-T%02d'%i
   old=R/('bkstage'+suffix.lower()+'t'+str(i))
   if (old/'plan.json').exists() or not old.exists():continue
   if (dest/tid/'summary.json').exists():continue
   try:trial(obs,paths,tid,dest/tid,seeds)
   except Exception:traceback.print_exc()

