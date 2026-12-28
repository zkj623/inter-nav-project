"""Sequential multi-load routes using observations only. CPU candidate search, not actuation."""
import sys,os,time,copy,itertools,json,traceback,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from bk_staged import (R,ROOT,B,C,MODEL,read,sha,setup,scene,Transfer,unpack,
                      rotate,rot,head,try_one,loaded_envelope,P,point,replan)
from staging import overlap
from v1_release import emit
sys.path.append(str(ROOT))
from flex import check
APP=ROOT/'agents/approach'
HERE=Path(__file__).resolve().parent
def plain(x):return json.loads(json.dumps(x,default=lambda x:x.tolist()))
"""Dataset adapter + policy. Only the adapter and report writer receive an episode identifier."""
import hashlib
from bk_core import Strategy
from v1_guard import load_geo
def choose_sequence(scan,fields,walls,mesh,state,goal,layout):
    request={'scene':'map','instances':3,'category':'basket_woven'}
    s=scene(request,dict(scan,scene='map'),fields,mesh)
    req=dict(id='episode',start_position_m=state['position'],start_yaw_rad=state['yaw'],goal_position_m=goal,goal_tolerance_m=.5)
    planner=Strategy(s,walls,mesh,True)
    ans=planner.solve_request(req)
    if not ans['sets']['guard'] and ans['sets']['nominal']:
        # Use the metric map only on routes where coarse cells block all choices.
        from bk_core import options
        import planner as grid
        planner=Strategy(s,layout['wall'],mesh,True)
        planner.floor=layout['passage'] & s.base['nominal']
        planner.tested['guard']=options(s,[grid.stamp(walls.shape,k['walk'],p) for k,p in zip(planner.kernel,planner.origin)],planner.floor)
        ans=planner.solve_request(req)
        ans['refined']=True
    return ans

def loadtask(tid,suffix=None):
    sid=tid[:3]
    cfg=read(R/'bkinput01/summary.json')
    dataset=R/'bkinput01/requests'/(sid+'.json')
    assert sha(dataset)==cfg['requests'][sid]
    req=read(dataset)
    t=next(v for v in req.pop('tasks') if v['id']==tid)
    pose=R/'capturer02'/sid/'tracks.json'
    obs=read(pose)
    assert obs['scene']==sid and obs['complete']
    f=R/'release01/inputs'/(sid+'.npz')
    assert sha(f)==cfg['static'][sid]==obs['static']
    with np.load(f)as z:fields=dict(z)
    wall=load_geo(sid,R/'v1geo01')
    walls=fields['blocked']|wall['full']|wall['low']
    mesh=MODEL/'object_assets/basket_woven.npz'
    assert sha(mesh)==cfg['mesh']
    state=dict(position=t['start_position_m'],yaw=t['start_yaw_rad'])
    path=R/'autogeometry1'/sid/'layout.npz'
    assert sha(path)==read(path.parent/'info.json')['map']
    layout=dict(np.load(path))
    solution=choose_sequence(obs,fields,walls,mesh,state,t['goal_position_m'],layout)
    if not solution['sets']['guard'] and solution['sets']['nominal']:
        # Exact standard nominal mask + explicit 4-band outline. Never change the
        # benchmark map, target, contact limits or the actual physical scene.
        from bk_core import options
        sm=scene(req,obs,fields,mesh)
        planner=Strategy(sm,layout['wall'],mesh,True)
        planner.floor=sm.base['nominal'].copy()
        planner.tested['guard']=options(sm,[v[0]['nominal']for v in sm.masks],planner.floor)
        solution=planner.solve_request(dict(t,id="episode"))
        solution['task']='episode'
        solution['refined']=True
        solution['full_shape']=True
    sequence=(solution['plan'] or {}).get('stages',[])
    if not sequence and solution['sets']['guard'] and len(solution['sets']['guard'][0])==1:
        key=solution['sets']['guard'][0][0]
        sequence=[dict(key=key,estimated_xy_m=obs['tracks'][key]['xy'])]
    fingerprint=hashlib.sha256(json.dumps(plain(solution),sort_keys=True).encode()).hexdigest()
    return dict(req=req,obs=obs,fields=fields,mesh=mesh,pose=pose,task=t,stages=sequence,suffix='depth3',
        layout=layout,decision=fingerprint,obs_sha=sha(pose),decision_log=solution)

def plan_all(group,tids):
    setup()
    for tid in tids:
        dst=ROOT/'agents/vision/multi'/group/tid
        print('BEGIN',tid,time.time())
        try:
            task=loadtask(tid)
            t=task['task'];obs=task['obs']
            print('CHOICE',tid,[v['key'] for v in task['stages']],task['decision_log']['next_step'])
            steps=None
            if task['stages'] and not connect(task,obs):
                # Tiered attempts share one motion library, robot, start and goal.
                # The first tier protects the entire sweep from vertical floor lips.
                from floor_paths import rugs
                tiers=[('flat',False,22,2),('standard',False,15,2),('link',False,18,2),('link',True,13,1)]
                for method,secondary,n,pad in tiers:
                    if method=='flat' and not rugs(task['req']['scene']):continue
                    task.update(method=method,secondary=secondary)
                    print('SEARCH',method,secondary)
                    steps=search(task,obs,np.array(t['start_position_m'][:2]),t['start_yaw_rad'],budget=[n],extra=pad,dests=2)
                    if steps:break
            if steps:output(task,steps,dst)
            else:dst.mkdir(parents=True)
            emit(dst/'decision.json',task['decision_log'])
            print('END',tid,len(steps or []),time.time())
        except Exception:
            traceback.print_exc()
            print('ERROR',tid)


@lru_cache(None)
def seed(name,inverse=False):
 if name=='bkseed02':
  p=R/name;fk=R/'bkfk03/summary.json';skill=read(B/'basket_test/grasp_seed.json')['plan']
  inf=read(p/'summary.json');sc=read(fk)
  assert inf['commit']==C and inf['origin']==sha(B/'basket_test/grasp_seed.json')
  assert all(not z['self_samples'] and z['limit_excess']<1.e-5 for z in inf['phases'])
  assert sc['seed']==inf['files']['motion.json'] and all(not z['other'] for z in sc['profile'])
  assert all(z['min_other_mm']>=10 for z in sc['profile'] if z['phase']in('lean','unfold'))
 else:
  p=APP/'seeds'/name;fk=APP/'inverse'/name/'check.json' if inverse else p/'fk.json'
  if not fk.is_file():return
  inf=check(p,fk);skill=read(p/'skill.json')
  assert all(abs(head(row['angle']-skill['object_yaw_deg']-180*int(inverse)))<.01 for row in read(fk)['profile'])
 for f in ['motion.json','envelope.npz']:assert inf['files'][f]==sha(p/f)
 return dict(bank=dict(np.load(p/'envelope.npz')),skill=skill,seed=p,fk=fk,hash=sha(p/'motion.json'))
def library():
 for name in ['bkseed02']+sorted(x.name for x in (APP/'seeds').iterdir() if (x/'fk.json').is_file()):
  for inv in [False,True]:
   try:x=seed(name,inv)
   except (AssertionError,KeyError,FileNotFoundError):continue
   if x:yield name,inv,x
def context(task,observations,key):
 s=scene(task['req'],observations,task['fields'],task['mesh'])
 eng=Transfer(task['task']['id'][:3],s,observations['tracks'])
 j=next(j for j,o in enumerate(s.items)if o.key==key)
 occ,free=eng.context((),j)
 if task['decision_log'].get('refined') or task.get('secondary'):
  layers=task['layout']
  free=s.base['nominal'].copy() if (task['decision_log'].get('full_shape') or task.get('secondary')) else layers['passage'] & s.base['nominal']
  occ=occ.copy();occ[0]&=~layers['support']
  for u in range(len(s.items)):
   if u!=j:
    occ|=eng.others[u][0]
    free&=~s.masks[u][0]['nominal']
 s.room_id=task['req']['scene']
 return s,occ,free
def choices(ctx,tr,start,yaw):
 s,occ,free=ctx;theta=tr['yaw'];c=np.array(tr['xy']);a=s.cell(start)
 if not free[a]:return []
 from bk_staged import component
 j=next(j for j,z in enumerate(s.items)if z.key==tr["track"])
 area=component(free&~s.masks[j][0]["nominal"],a)
 valid=[]
 widths=ndi.distance_transform_edt(free)*P
 for name,flip,se in library():
  skill=se['skill'];bank=se['bank'];hd=head(theta-skill['object_yaw_deg']+180*flip)
  direction=rot(hd)[:,0];offset=rot(hd)@skill['object_position'][:2];pick=c-offset;stand=pick-direction*.18
  try:p=s.cell(pick);b=s.cell(stand)
  except ValueError:continue
  if not (free[p] and free[b] and area[b]):continue
  arms=rotate(bank['open'],hd)
  if any(overlap(occ,arms,b)) or any(overlap(occ,arms,p)):continue
  if any(overlap(occ,rotate(bank['lean'],hd),p)) or any(overlap(occ,loaded_envelope(rotate(bank['high'],hd),offset,theta),p)):continue

  if any(any(overlap(occ,arms,s.cell(stand+f*(pick-stand)))) for f in np.linspace(.01,.99,44)):continue
  # Prefer a neutral, accessible grasp with space on approach.
  theta_cost=abs(head(skill['object_yaw_deg']-90))
  reach_cost=math.dist(skill['object_position'][:2],[.58248,0])
  clearance=min(widths[p],widths[b],.30)
  priority=.021*theta_cost+.05*flip+.19*math.dist(stand,start)+.0018*abs(head(hd-yaw))+1.9*reach_cost-.55*clearance
  if name=='bkseed02':priority-=.28
  # Penalize docking on a step. A small contact shift matters less than
  # an unstable base beneath the two arms.
  from floor_paths import ruggap,tile_wheel_offsets
  gap=ruggap(s.room_id,tile_wheel_offsets(hd)+pick)
  priority+=max(0.,.052-float(gap.min()))*25.

  if not (s.base['nominal'][p] and s.base['nominal'][b]):continue
  valid.append((priority,name,flip,hd))
 # Diversify headings before retrying more cramped variants.
 ranked=[]; bins=Counter()
 for score,name,flip,hd in sorted(valid):
  k=round(hd/6.)
  ranked.append((score+.24*bins[k],name,flip,hd));bins[k]+=1
 return sorted(ranked)
from bk_staged import *
hits=Counter()
def after(room,origin,seeds,landing,drop,back,start,goal,params,build=False):
    rest,opened,fold=room
    st,op,sw=seeds
    depart=stamp(rest,st,origin,landing)
    open_map=stamp(opened,op,origin,landing)
    fold_map=stamp(fold,sw,origin,landing)
    a=point(origin,start);g=point(origin,goal);u=point(origin,back)
    if not depart[a]:hits['start']+=1;return None
    if not depart[g]:hits['goal']+=1;return None
    if not open_map[u]:hits['back']+=1;return None
    linked=component(depart,g)
    if not linked[a]:hits['link']+=1;return None
    # Target-vs-base near the last 18 cm is sampled in the separate
    # triangle test and monitored at runtime. All other obstacles present.
    if not valid(opened,line(origin,drop,np.subtract(back,drop))):hits['retreat']+=1;return None
    area=component(open_map,u)
    site=approach_bay(origin,linked,area,fold_map,back)
    if site is None:hits['fold']+=1;return None
    if not build:return float(np.linalg.norm(site-back))
    return dict(retreat=np.asarray(back).tolist(),fold_xy=site.tolist(),to_fold=simple(origin,open_map,back,site),exit=simple(origin,depart,site,goal))

def rank_variant(ctx,track,heading,tag):
    s,g,req,occ,free,bank,skill,extra=ctx
    c=np.array(track['xy']);theta=track['yaw'];asset=track['asset']
    start=np.array(req['start_position_m'][:2]);goal=np.array(req['goal_position_m'][:2])
    yaw=math.degrees(req['start_yaw_rad'])
    d=rot(heading)[:,0];offset=rot(heading)@np.asarray(skill['object_position'][:2])
    pick=c-offset;approach=pick-d*.18
    stow=rotate(bank['rest'],heading);first=rotate(bank['rest'],yaw)
    turn=np.zeros_like(stow)
    diff=head(heading-yaw)
    for a in np.linspace(yaw,yaw+diff,1+max(2,int(abs(diff)/3))):turn|=rotate(bank['rest'],a)
    arc=rotate(bank['lean'],heading);fold=rotate(bank['fold'],heading);arms=rotate(bank['open'],heading)
    loaded=loaded_envelope(rotate(bank['high'],heading),offset,theta)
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
    # Optimize the final docking vector under a no-corner-cutting constraint.
    if not (open_area[b] and valid(opened,line(g,approach,pick-approach))):
        tangent=d[::-1]*[-1,1]
        for depth in [.18,.21,.15,.24,.27,.30]:
            approaches=[pick-d*depth+tangent*side for side in [.0,.018,-.018,.036,-.036,.054,-.054,.072,-.072]]
            q=next((v for v in approaches if open_area[s.cell(v)] and valid(opened,line(g,v,pick-v))),None)
            if q is not None:
                approach=q;b=s.cell(q)
                break
    screen=dict(task=req['id'],key=track['track'],orientation=tag,heading=heading,initial=int(initial[a]),approach=int(open_area[b]),near=int(valid(opened,line(g,approach,pick-approach))),reach=int(reach[p]),load=int(carry[p]),goal=int(wide[final]),turn=0,bay=0,tested=0,exits=0,choice=None)
    needed=['initial','approach','near','reach','load','goal']
    pivot_mode=(req.get('secondary',False) and req.get('method')!='link') or not (wide[a] and wide[final] and component(wide,a)[final])
    screen['pivot']=pivot_mode
    if pivot_mode:needed.remove('goal')
    if not all(screen[z]for z in needed):return screen,None
    start_zone=component(initial,a)
    from_arm=component(open_area,b)
    common=start_zone&rotate_room
    labels=cv2.connectedComponents(ingress.astype('u1'),connectivity=4)[1]
    reachable=np.isin(labels,np.unique(labels[common]))&ingress
    if not reachable.any():return screen,None
    screen['turn']=1
    if req.get('method')=='flat':
        from floor_paths import protected,rugmargin
        if rugmargin(s.room_id,heading,[approach,pick])<.008:return screen,None
        safe=protected(s.room_id,g,np.ones_like(free)&(open_area|carry|ingress|opened|wide),heading,.016)
        from_arm=component(open_area&safe,b)
        if not from_arm.any():return screen,None
        carry=carry&safe
    site=approach_bay(g,reachable,from_arm,bays,approach)
    if site is None:return screen,None
    screen['bay']=1
    point_turn=pick_turn(s,start,site,initial,ingress,rotate_room)
    if req.get('method')=='link':carry=carry&reach
    body=component(carry,p)
    if not body.any():return screen,None
    clear=ndi.distance_transform_edt((wide&reach&carry))*.03
    guard=masks(theta,seeds,extra,3. if extra==1 else 7.)
    candidates=np.argwhere(body&reach&wide)
    step=(candidates-np.array(p))[:,::-1]*P
    cost=np.linalg.norm(step,axis=1)
    ok=(cost>=.15)&(cost<=3.25)
    for fraction in (() if req.get("method")=="link" else np.linspace(0.,1.,49)):
        rc=np.rint((pick+fraction*step-g)/.03).astype(int)[:,::-1]
        ok&=reach[rc[:,0],rc[:,1]]
    candidates=candidates[ok];step=step[ok];cost=cost[ok]
    if not len(step):return screen,None
    # Favor transport corridors where none of the four wheels have to mount a step.
    from floor_paths import ruggap,tile_wheel_offsets,rugs
    gap=np.full(len(step),.15)
    if rugs(s.room_id):
        contact=pick+tile_wheel_offsets(heading)
        for fraction in [.2,.4,.6,.8,1.]:
            pts=contact[None,:,:]+step[:,None,:]*fraction
            gap=np.minimum(gap,ruggap(s.room_id,pts.reshape(-1,2)).reshape(-1,4).min(1))
    rank=cost-.16*np.minimum(clear[tuple(candidates.T)],.4)+.06*np.abs(step@d)/np.maximum(cost,1e-6)
    if req["placement_search_hint"] is not None:rank=rank*.20+np.linalg.norm(step+c-np.array(req["placement_search_hint"]),axis=1)
    rank+=5.*np.clip(.04-gap,0.,.12)
    from pivotlib import make_pivot,with_pivot
    func=with_pivot if pivot_mode else after
    args=make_pivot(ctx,track,heading,stow,wide) if pivot_mode else None
    if pivot_mode and not args:
        if not wide[a] or not wide[final] or not component(wide,a)[final]:return screen,None
        pivot_mode=False;func=after
    if pivot_mode:print("PIVOT",req["id"],heading,"to",args[0])
    best=None;seen=set();hits.clear()
    for i in rank.argsort(kind='stable'):
        delta=step[i];trial=tuple(np.rint(delta/(P*2)).astype(int))
        if trial in seen:continue
        seen.add(trial)
        drop=pick+delta;landing=c+delta;back=approach+delta
        if not (0<=s.cell(landing)[0]<wide.shape[0]):continue
        if screen['tested']>=(700 if pivot_mode else 1350):break
        screen['tested']+=1
        if not (body[s.cell(drop)] and wide[s.cell(back)] and reach[s.cell(drop)]):continue
        if req.get('method')!='link' and not valid(reach,line(g,pick,delta)):continue
        if req.get('method')=='flat' and not valid(safe,line(g,drop,back-drop)):continue
        direct=valid(carry,line(g,pick,delta))
        last=func(room,g,guard,landing,drop,back,start,goal,args)
        if last is None:continue
        if not direct:
            try:cr=simple(g,carry,pick,drop)
            except (ValueError,AssertionError):continue
            if cr['length_m']>4.5 or not all(valid(carry,line(g,a,np.subtract(b,a))) for a,b in zip(cr['waypoints'],cr['waypoints'][1:])):continue
        screen['exits']+=1
        quality=rank[i]+(0. if direct else .1+.55*(cr["length_m"]-cost[i]))+.08*last-.32*min(.26,clear[s.cell(drop)])
        if best is None or quality<best[0]:best=(quality,landing,drop,back,cost[i])
        if screen['exits']>=15:break
    if best is None:print("EXIT",req["id"],tag,heading,dict(hits));return screen,None
    _,landing,drop,back,distance=best
    planned=func(room,g,guard,landing,drop,back,start,goal,args,True)
    h1=simple(g,initial,start,point_turn);h2=simple(g,ingress,point_turn,site)
    extended=simple(g,open_area,site,approach);h3=planned['exit']
    layers=dict(origin=g,stowed=wide,opened=opened,fold=expand,rest=stow,arms=arms,expand=fold,first=initial,ingress=ingress,approach=open_area,turn=rotate_room,arc=reach,carry=carry)
    screen['choice']=distance
    result=dict(task=req['id'],scene=req['id'][:3],asset=asset,key=track['track'],pick=pick,expected_xy=c,object_yaw_deg=theta,base_yaw_deg=heading,stand=approach,unfold_xy=site,open_path=extended,turn=point_turn,orientation=tag,drop=drop,landing=landing,retreat=back,planned=planned,start=start,goal=goal,yaw_rad=req['start_yaw_rad'],entry=h1,ingress=h2,egress=h3,distance_m=distance,additional_cells=extra,source_views=track['measurement']['views'],spread_mm=track['pair_spread_mm'],physical_execution_authorized=False)
    if not valid(carry,line(g,pick,drop-pick)):
        result['carry_path']=simple(g,carry,pick,drop)
        print("CURVE",req['id'],track['track'],len(result["carry_path"]["waypoints"]))
    if pivot_mode:result['exit_heading_deg']=args[0];layers.update(args[1])
    from pivotlib import terrain_pivot
    terrain_pivot(result,layers,ctx)
    return screen,(result,layers)

def destinations(ctx,task,i,hd,bank):
 s,occ,free=ctx
 if i==len(task['stages'])-1:
  yield np.array(task['task']['goal_position_m'][:2]);return
 cells=np.array(task['stages'][i+1]['entry']['cells'])
 width=ndi.distance_transform_edt(free)*P
 xy=s.origin+P*cells[:,::-1]
 tgt=np.array(task['stages'][i+1]['estimated_xy_m'])
 source=np.array(task['stages'][i]['estimated_xy_m'])
 merit=width[tuple(cells.T)].clip(0,.45)-.08*np.abs(np.linalg.norm(xy-tgt,axis=1)-1.25)+.25*np.linalg.norm(xy-source,axis=1).clip(0.,1.6)
 if task.get('method')!='link':merit=merit*.14+np.linspace(0,1,len(merit))
 used=[];m=rotate(bank['rest'],hd)
 for j in np.argsort(-merit):
  r=tuple(cells[j])
  if not free[r] or any(overlap(occ,m,r)):continue
  if any(math.dist(xy[j],p)<.3 for p in used):continue
  used.append(xy[j]);yield xy[j]
  if len(used)>=3:return
def update(obs,key,xy,yaw):
 o=copy.deepcopy(obs);tr=o['tracks'][key]
 tr.update(xy=list(xy),xyz_m=[*xy,0.],yaw=float(yaw))
 return o
def connect(task,obs):
 s=scene(task['req'],obs,task['fields'],task['mesh'])
 return s.connects([],s.cell(task['task']['start_position_m']),s.cell(task['task']['goal_position_m']))
def search(task,obs,start,yaw,i=0,budget=None,favored=None,extra=2,dests=1):
 if budget is None:budget=[26]
 tid=task['task']['id']
 if i==len(task['stages']):return [] if connect(task,obs) else None
 key=task['stages'][i]['key'];tr=obs['tracks'][key]
 assert tr['status']!='rescan' and tr['pair_spread_mm']<=20
 ctx=context(task,obs,key);s,occ,free=ctx
 advance=None
 baseline=seed('bkseed02',False)
 if any(overlap(occ,rotate(baseline['bank']['rest'],math.degrees(yaw)),s.cell(start))):
  if i:return None
  sys.path.append(str(APP))
  from starter import startcheck
  try:
   advance,proof=startcheck(((s,s.origin,task['task'],occ,free,baseline['bank'],baseline['skill'],extra),tr,0,0))
  except (ValueError,AssertionError):return None
 opts=choices(ctx,tr,start,math.degrees(yaw))
 if favored and i<len(favored):
  wanted=favored[i];opts.sort(key=lambda v:(v[1],v[2])!=(wanted['family'],wanted['inverse']))
 print(tid,'stage',i,key,len(opts),'opts',[(n[:8],f,round(h,2))for _,n,f,h in opts[:3]],flush=True)
 tried=set()
 for score,name,inv,hd in opts:
  se=seed(name,inv)
  for g,goal in enumerate(destinations(ctx,task,i,hd,se['bank'])):
   if g>=dests:break
   if budget[0]<=0:return None
   budget[0]-=1
   t=dict(task['task'],start_position_m=[*start,0.],goal_position_m=[*goal,0.],start_yaw_rad=yaw)
   t['secondary']=task.get('secondary',False)
   t['method']=task.get('method','standard')
   x=(s,s.origin,t,occ,free,se['bank'],se['skill'],extra)
   t["placement_search_hint"]=task["stages"][i].get("landing_xy_m") if len(task["stages"])>1 else None
   try:
    if advance is not None:
     from startstaged import try_one as cleared
     rep,case=cleared(x,tr,hd,'opposite_hypothesis' if inv else 'primary',advance,proof)
    else:rep,case=rank_variant(x,tr,hd,'opposite_hypothesis' if inv else 'primary')
   except (AssertionError,ValueError) as err:
    print('GEOM-ERROR',tid,i,name,str(err));continue
   if not case:
    print('SKIP',tid,i,name,inv,g,[k for k in ('initial','goal','near','approach','turn','bay')if not rep[k]],rep['tested'],flush=True);continue
   plan,layers=case;print('OK',tid,i,name,inv,rep['exits'],np.round(plan['landing'],3),np.round(goal,3),flush=True)
   plan['secondary']=task.get('secondary',False)
   plan['method']=t['method']
   step=dict(plan=plan,layers=layers,rep=rep,family=name,inverse=inv)
   new=update(obs,key,plan['landing'],tr['yaw'])
   tag=(tuple(np.round(plan['landing'],2)),round(hd,1),tuple(goal))
   if tag in tried:continue
   tried.add(tag)
   later=search(task,new,goal,math.radians(plan.get("exit_heading_deg",hd)),i+1,budget,favored,extra,dests)
   if later is not None:return [step]+later
 return None
def output(task,steps,out,i0=0):
 out.mkdir(parents=True,exist_ok=False)
 bindings=[]
 for k,step in enumerate(steps,i0):
  p=out/('stage%d'%k);p.mkdir();plan=step['plan'];se=seed(step['family'],step['inverse'])
  np.savez_compressed(p/'layers.npz',**step['layers'])
  plan.update(code=sha(ROOT/'scripts/bk_staged.py'),selector=sha(Path(__file__)),release=C,source=str(task['pose'].relative_to(R)),
              estimate=task['obs_sha'],grid=sha(p/'layers.npz'),motion=se['hash'],decision=task['decision'],
              view_count=task['obs']['frames'],triangle_screen=sha(se['fk']),seed_name=step['family'],
              scope='Sequential CPU candidate with a temporary handoff waypoint before next pickup. Requires fresh post-release replan.')
  emit(p/'plan.json',plan);emit(p/'screen.json',step['rep'])
  bindings.append(dict(index=k,key=plan['key'],family=step['family'],inverse=step['inverse'],heading=plan['base_yaw_deg'],distance_m=plan['distance_m'],plan_sha=sha(p/'plan.json'),motion_sha=se['hash'],fk_sha=sha(se['fk']),fk=str(se['fk'].relative_to(ROOT)),motion=str((se['seed']/'motion.json').relative_to(ROOT)),start=plan['start'],goal=plan['goal']))
 emit(out/'summary.json',dict(task=task['task']['id'],source=task['suffix'],original_request=task['task'],stages=bindings,physical_execution_authorized=False))

if __name__=="__main__":plan_all(sys.argv[1],sys.argv[2:])
