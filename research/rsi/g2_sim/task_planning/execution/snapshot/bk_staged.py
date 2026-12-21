"""Four height-band candidate selection for the exact G2 basket seed.
No actor IDs, benchmark position, parking markers or task class inputs.
"""
from pathlib import Path
import sys,os,math,itertools
from collections import Counter
import numpy as np,cv2
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from v1_release import R,ROOT,MODEL,read,sha,emit,table
from bk_source import B,C
from bk_paths import unpack
from bk_core import scene
import planner,staging,refine_exit
from v1_case_graph import setup,route
from v1_robustslide import valid
from v1_s10_graph import component,pick_turn
from v1_transport import Transfer
from staging import dilated,obstacle
from perception import rotation
P=.03
def rot(deg):return rotation(deg)[:2,:2]
def head(x):return (float(x)+180.)%360.-180.
def rotate(a,ang):
    out=np.zeros_like(a);n=a.shape[-1]
    matrix=cv2.getRotationMatrix2D((n//2,n//2),-float(ang),1.)
    for k,v in enumerate(a):out[k]=cv2.warpAffine(v.astype('f4'),matrix,(n,n),flags=cv2.INTER_LINEAR)>.12
    return out.astype(bool)
def point(origin,xy):return tuple(np.rint((np.asarray(xy)[:2]-origin)/P).astype(int)[::-1])
def line(origin,xy,shift):
    n=max(4,int(math.ceil(np.linalg.norm(shift)/.004)))
    return [point(origin,p)for p in np.linspace(xy,np.asarray(xy)+shift,n+1)]
def K(asset,theta,stow,guard):
    if guard:return refine_exit.kernel_union(asset,float(theta),stow)
    a=obstacle(asset,round(theta,3))
    # Physical mask alone covers the last 18 cm of precision docking.
    b=np.zeros((151,151),bool)
    for u,v in zip(a,stow):
        n=(151-u.shape[-1])//2
        b|=fftconvolve(np.pad(u.astype('f4'),n),v[::-1,::-1].astype('f4'),mode='same')>.5
    return b
def stamp(f,k,g,centroid):
    return f&~planner.stamp(f.shape,k,point(g,centroid))
def simple(origin,grid,here,dest):
    if point(origin,here)==point(origin,dest):return dict(length_m=math.dist(here,dest),waypoints=[list(here),list(dest)],path=[list(here),list(dest)])
    return route(origin,grid,here,dest)
def loaded_envelope(image,offset,theta):
    out=image.copy().astype('u1');a=obstacle('basket_woven',round(theta,3))
    # Carry the full horizontal silhouette translated by the seed offset.
    # Low and middle layers contain the load at either floor or 0.20 m lift.
    mask=np.any(a,axis=0)
    loc=point(np.array([-out.shape[-1]//2+1]*2)*P,offset)
    for j in (0,1):out[j]|=planner.stamp(out[j].shape,mask,loc).astype('u1')
    return out.astype(bool)
def approach_bay(origin,endpoints,wide,gate,dock):
    # The robot may expand or fold only in a common component whose
    # measured swept envelope fits. No place in this set means a hold.
    both=endpoints&wide&gate
    pos=np.argwhere(both)
    if not len(pos):return None
    dt=ndi.distance_transform_edt(both)*P
    xy=origin+P*pos[:,::-1]
    dist=np.linalg.norm(xy-dock,axis=1)-.45*np.minimum(dt[both],.16)
    return xy[int(dist.argmin())]
def after(room,origin,seeds,landing,drop,back,start,goal,params,build=False):
    rest,opened,fold=room
    st,op,sw=seeds
    depart=stamp(rest,st,origin,landing)
    open_map=stamp(opened,op,origin,landing)
    fold_map=stamp(fold,sw,origin,landing)
    a=point(origin,start);g=point(origin,goal);u=point(origin,back)
    if not (depart[a] and depart[g] and open_map[u]):return None
    linked=component(depart,g)
    if not linked[a]:return None
    # Target-vs-base near the last 18 cm is sampled in the separate
    # triangle test and monitored at runtime. All other obstacles present.
    if not valid(opened,line(origin,drop,np.subtract(back,drop))):return None
    area=component(open_map,u)
    site=approach_bay(origin,linked,area,fold_map,back)
    if site is None:return None
    if not build:return float(np.linalg.norm(site-back))
    return dict(retreat=np.asarray(back).tolist(),fold_xy=site.tolist(),to_fold=simple(origin,open_map,back,site),exit=simple(origin,depart,site,goal))
def masks(theta,seeds,pad=1,radius=3.):
    shapes=[]
    for posture in seeds:
        k=np.zeros((151,151),bool)
        for delta in ([0.]if radius==0.else[-radius,0.,radius]):
            k|=K('basket_woven',head(theta+delta),posture,True)
        if pad:k=ndi.binary_dilation(k,np.ones((3,3),bool),iterations=pad)
        shapes.append(k)
    return shapes
def replan(plan,where,observe,base,clearance=1):
    assert sha(where)==plan['grid'] and observe['accepted']
    setup()
    with np.load(where) as f:
        room=[f[k]for k in ('stowed','opened','fold')]
        seeds=[f[k]for k in ('rest','arms','expand')]
        origin=f['origin']
    q=observe['estimate'];assert q['asset']==plan['asset']=='basket_woven'
    shift=np.subtract(q['xy'],plan['landing']);d=rot(plan['base_yaw_deg'])[:,0]
    if np.linalg.norm(shift)>.070 or np.dot(shift,d)<-.013:
        return dict(found=False,reason='estimated basket too close or off planned placement',shift_m=shift.tolist())
    k=masks(q['yaw'],seeds,clearance,0.)
    r=after(room,origin,k,q['xy'],base[:2],plan['retreat'],plan['start'],plan['goal'],None,True)
    return dict(found=True,**r)if r else dict(found=False,reason='no guarded post-release replan')
def try_one(ctx,track,heading,tag):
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
    screen=dict(task=req['id'],key=track['track'],orientation=tag,heading=heading,initial=int(initial[a]),approach=int(open_area[b]),near=int(valid(opened,line(g,approach,pick-approach))),reach=int(reach[p]),load=int(carry[p]),goal=int(wide[final]),turn=0,bay=0,tested=0,exits=0,choice=None)
    needed=['initial','approach','near','reach','load','goal']
    if not all(screen[z]for z in needed):return screen,None
    start_zone=component(initial,a)
    from_arm=component(open_area,b)
    common=start_zone&rotate_room
    labels=cv2.connectedComponents(ingress.astype('u1'),connectivity=4)[1]
    reachable=np.isin(labels,np.unique(labels[common]))&ingress
    if not reachable.any():return screen,None
    screen['turn']=1
    site=approach_bay(g,reachable,from_arm,bays,approach)
    if site is None:return screen,None
    screen['bay']=1
    point_turn=pick_turn(s,start,site,initial,ingress,rotate_room)
    body=component(carry,p)
    clear=ndi.distance_transform_edt((wide&reach&carry))*.03
    guard=masks(theta,seeds,extra,7.)
    candidates=np.argwhere(body&reach&wide)
    step=(candidates-np.array(p))[:,::-1]*P
    cost=np.linalg.norm(step,axis=1)
    ok=(cost>=.15)&(cost<=1.65)
    candidates=candidates[ok];step=step[ok];cost=cost[ok]
    if not len(step):return screen,None
    rank=cost-.16*np.minimum(clear[tuple(candidates.T)],.4)+.06*np.abs(step@d)/np.maximum(cost,1e-6)
    best=None;seen=set()
    for i in rank.argsort(kind='stable'):
        delta=step[i];trial=tuple(np.rint(delta/(P*2)).astype(int))
        if trial in seen:continue
        seen.add(trial)
        drop=pick+delta;landing=c+delta;back=approach+delta
        if not (0<=s.cell(landing)[0]<wide.shape[0]):continue
        screen['tested']+=1
        if not (body[s.cell(drop)] and wide[s.cell(back)] and reach[s.cell(drop)]):continue
        if not valid(carry,line(g,pick,delta)):continue
        last=after(room,g,guard,landing,drop,back,start,goal,None)
        if last is None:continue
        screen['exits']+=1
        quality=rank[i]+.08*last-.32*min(.26,clear[s.cell(drop)])
        if best is None or quality<best[0]:best=(quality,landing,drop,back,cost[i])
        if screen['exits']>=16:break
    if best is None:return screen,None
    _,landing,drop,back,distance=best
    planned=after(room,g,guard,landing,drop,back,start,goal,None,True)
    h1=simple(g,initial,start,point_turn);h2=simple(g,ingress,point_turn,site)
    extended=simple(g,open_area,site,approach);h3=planned['exit']
    layers=dict(origin=g,stowed=wide,opened=opened,fold=expand,rest=stow,arms=arms,expand=fold,first=initial,ingress=ingress,approach=open_area,turn=rotate_room,arc=reach,carry=carry)
    screen['choice']=distance
    result=dict(task=req['id'],scene=req['id'][:3],asset=asset,key=track['track'],pick=pick,expected_xy=c,object_yaw_deg=theta,base_yaw_deg=heading,stand=approach,unfold_xy=site,open_path=extended,turn=point_turn,orientation=tag,drop=drop,landing=landing,retreat=back,planned=planned,start=start,goal=goal,yaw_rad=req['start_yaw_rad'],entry=h1,ingress=h2,egress=h3,distance_m=distance,additional_cells=extra,source_views=track['measurement']['views'],spread_mm=track['pair_spread_mm'],physical_execution_authorized=False)
    return screen,(result,layers)
def design(src,paths,out,tid,extra=2):
    assert __debug__ and all(p.parent==R for p in [src,paths,out]) and not out.exists()
    main=read(paths/'summary.json');assert main['source_hash']==sha(src/'summary.json') and main['scene']==tid[:3]
    req,obs,base,wall,mesh,pose=unpack(src,main['policy'])
    assert pose and sha(pose)==main['obs'] and obs['complete']
    fid='robust/'+tid+'.json';assert sha(paths/fid)==main['decisions'][fid]
    label=read(paths/fid)
    t=next(x for x in req['tasks']if x['id']==tid)
    choices=label['sets']['guard']
    assert choices and all(len(q)==1 for q in choices)
    setup()
    s=scene(req,obs,base,mesh);g=s.origin
    eng=Transfer(tid[:3],s,obs['tracks'])
    seed=R/'bkseed02';checked=read(seed/'summary.json')
    assert checked['commit']==C and all(not x['self_samples'] and x['limit_excess']<1.e-5 for x in checked['phases'])
    fk=read(R/'bkfk03/summary.json')
    assert fk['seed']==checked['files']['motion.json'] and all(not r['other'] for r in fk['profile'])
    assert all(r['min_other_mm']>=10. for r in fk['profile'] if r['phase'] in ('lean','unfold'))
    assert sha(seed/'envelope.npz')==checked['files']['envelope.npz']
    with np.load(seed/'envelope.npz')as v:bank={k:v[k] for k in v}
    f=B/'basket_test/grasp_seed.json';assert sha(f)==checked['origin']
    skill=read(f)['plan'];screens=[];plans=[]
    for key, in choices:
        tr=obs['tracks'][key];j=next(i for i,z in enumerate(s.items)if z.key==key)
        occ,free=eng.context((),j)
        ctx=s,g,t,occ,free,bank,skill,extra
        assert tr['pair_spread_mm']<=20 and tr['status']!='rescan'
        for tag,flip in [('primary',0.),('opposite_hypothesis',180.)]:
            heading=head(tr['yaw']-skill['object_yaw_deg']+flip)
            report,case=try_one(ctx,tr,heading,tag)
            print('GEOM',key,tag,[(k,v) for k,v in report.items()if k not in ('task','key','orientation')],flush=True)
            screens.append(report)
            if case:plans.append(case)
    out.mkdir();table(out/'candidates.csv',screens)
    if plans:
        plan,layers=min(plans,key=lambda q:(q[0]['orientation']!='primary',q[0]['distance_m']))
        np.savez_compressed(out/'layers.npz',**layers)
        plan.update(release=C,code=sha(Path(__file__)),estimate=main['obs'],source=str(pose.relative_to(R)),decision=main['decisions'][fid],motion=checked['files']['motion.json'],grid=sha(out/'layers.npz'),view_count=main['frames'],triangle_screen=sha(R/'bkfk03/summary.json'),scope='Candidate for simulator preflight only. No actor ID or assigned placement. Fixed hand target in the estimated object frame, separate locations for unfolding and folding, sampled 39-link triangle clearance during nominal close docking, four height bands for the room and a direct carry. Alternative release. Opposite orientation requires independent testing.')
        emit(out/'plan.json',plan)
        print('BASKET',tid,plan['key'],plan['orientation'],[round(float(z),3)for z in [plan['entry']['length_m'],plan['ingress']['length_m'],plan['distance_m'],plan['egress']['length_m']]],flush=True)
    emit(out/'summary.json',dict(task=tid,code=sha(Path(__file__)),sources=sha(paths/'summary.json'),options=screens,chosen=sha(out/'plan.json')if plans else None,physical_execution_authorized=False))
if __name__=='__main__':design(*(Path(x).resolve()for x in sys.argv[1:4]),sys.argv[4],int(sys.argv[5])if len(sys.argv)>5 else 2)
