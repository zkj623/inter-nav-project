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
def depart(whole,k,fast,origin,xy,drop,back,start,goal):
    mask=stamp(whole,k,origin,xy)
    near=stamp(whole,fast,origin,xy)
    a=point(origin,start);g=point(origin,goal);end=point(origin,back)
    if not valid(near,line(origin,drop,np.subtract(back,drop))):return False,'blocked_retreat'
    if not (mask[a]and mask[g]and mask[end]):return False,'blocked_endpoint'
    c=component(mask,g)
    return (True,'ok')if c[a]and c[end]else (False,'blocked_corridor')
def replan(plan,where,observe,base,clearance=1):
    assert sha(where)==plan['grid'] and observe['accepted']
    setup()
    with np.load(where)as f:
        wide=f['stowed'];origin=f['origin'];stow=f['rest']
    q=observe['estimate'];assert q['asset']==plan['asset']=='basket_woven'
    x=np.array(q['xy'])
    k=K(plan['asset'],q['yaw'],stow,True);quick=K(plan['asset'],q['yaw'],stow,False)
    if clearance:k=ndi.binary_dilation(k,np.ones((3,3),bool),iterations=clearance)
    guard=stamp(wide,k,origin,x);back=np.array(plan['retreat'])
    ok,why=depart(wide,k,quick,origin,x,base[:2],back,plan['start'],plan['goal'])
    if not ok:return dict(found=False,reason=why)
    return dict(found=True,retreat=back.tolist(),**route(origin,guard,back,plan['goal']))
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
    arc=rotate(bank['swept'],heading)
    loaded=loaded_envelope(rotate(bank['high'],heading),offset,theta)
    def free_for(m):return free&~dilated(occ,m)
    def block(m,shape,guard,pad=0):
        k=K(asset,theta,shape,guard)
        if pad:k=ndi.binary_dilation(k,np.ones((3,3),bool),iterations=pad)
        return stamp(m,k,g,c)
    wide=free_for(stow)
    ingress=block(wide,stow,True,1);initial=block(free_for(first),first,True,1)
    rotation_space=block(free_for(turn),turn,True,1);local=block(wide,stow,False)
    carry=free_for(loaded);reach=free_for(arc)
    a=s.cell(start);b=s.cell(approach);p=s.cell(pick);final=s.cell(goal)
    screen=dict(task=req['id'],key=track['track'],orientation=tag,heading=heading,initial=int(initial[a]),approach=int(ingress[b]),near=int(valid(local,line(g,approach,pick-approach))),reach=int(reach[p]),load=int(carry[p]),goal=int(wide[final]),turn=0,tested=0,exits=0,choice=None)
    necessary=['initial','approach','near','reach','load','goal']
    if not all(screen[z]for z in necessary):return screen,None
    try:point_turn=pick_turn(s,start,approach,initial,ingress,rotation_space)
    except AssertionError:return screen,None
    screen['turn']=1
    # Only release sites with room for a full reverse arm sweep are tested.
    body=component(carry,p)
    clear=ndi.distance_transform_edt((wide&reach&carry))*.03
    disk=K(asset,theta,stow,True)
    mask=ndi.binary_dilation(disk,np.ones((3,3),bool),iterations=1)
    adjusted=np.zeros_like(mask)
    for rad in [-7.,0.,7.]:
        adjusted|=K(asset,head(theta+rad),stow,True)
    adjusted=ndi.binary_dilation(adjusted,np.ones((3,3),bool),iterations=extra)
    fast=K(asset,theta,stow,False)
    candidates=np.argwhere(body&reach&wide)
    step=(candidates-np.array(p))[:,::-1]*P
    cost=np.linalg.norm(step,axis=1)
    ok=(cost>=.15)&(cost<=1.65)
    candidates=candidates[ok];step=step[ok];cost=cost[ok]
    if not len(step):return screen,None
    length=np.maximum(cost,1.e-6)
    rank=cost-.16*np.minimum(clear[tuple(candidates.T)],.4)+.06*np.abs(step@d)/length
    direction=step/length[:,None]
    best=None;seen=set()
    margin=ndi.distance_transform_edt(carry)*P
    for i in rank.argsort(kind='stable'):
        delta=step[i];trial=tuple(np.rint(delta/(P*2)).astype(int))
        if trial in seen:continue
        seen.add(trial)
        drop=pick+delta;landing=c+delta;retreat=approach+delta
        if not (0<=s.cell(landing)[0]<wide.shape[0]):continue
        screen['tested']+=1
        if not (body[s.cell(drop)] and wide[s.cell(retreat)] and reach[s.cell(drop)]):continue
        if not valid(carry,line(g,pick,delta)):continue
        safe,reason=depart(wide,adjusted,fast,g,landing,drop,retreat,start,goal)
        if not safe or not depart(wide,mask,fast,g,landing,drop,retreat,start,goal)[0]:continue
        screen['exits']+=1
        walk=stamp(wide,adjusted,g,landing)
        outdt=ndi.distance_transform_edt(walk)*P
        reserve=min(outdt[s.cell(retreat)],outdt[s.cell(goal)],clear[s.cell(drop)])
        quality=rank[i]-.55*min(.26,reserve)
        if best is None or quality<best[0]:best=(quality,landing,drop,retreat,walk,cost[i])
        if screen['exits']>=16:break
    if best is None:return screen,None
    _,landing,drop,back,exitmask,distance=best
    h1=simple(g,initial,start,point_turn);h2=simple(g,ingress,point_turn,approach)
    h3=simple(g,exitmask,back,goal)
    layers=dict(origin=g,stowed=wide,rest=stow,obstacles=occ,first=initial,ingress=ingress,near=local,turn=rotation_space,arc=reach,carry=carry,exit=exitmask)
    screen['choice']=distance
    result=dict(task=req['id'],scene=req['id'][:3],asset=asset,key=track['track'],pick=pick,expected_xy=c,object_yaw_deg=theta,base_yaw_deg=heading,stand=approach,turn=point_turn,orientation=tag,drop=drop,landing=landing,retreat=back,start=start,goal=goal,yaw_rad=req['start_yaw_rad'],entry=h1,ingress=h2,egress=h3,distance_m=distance,additional_cells=extra,source_views=track['measurement']['views'],spread_mm=track['pair_spread_mm'],physical_execution_authorized=False)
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
    seed=R/'bkseed01';checked=read(seed/'summary.json')
    assert checked['commit']==C and all(not x['self_samples'] and x['limit_excess']<1.e-5 for x in checked['phases'])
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
        plan.update(release=C,code=sha(Path(__file__)),estimate=main['obs'],source=str(pose.relative_to(R)),decision=main['decisions'][fid],motion=checked['files']['motion.json'],grid=sha(out/'layers.npz'),view_count=main['frames'],scope='Candidate for simulator preflight only. No actor ID or assigned placement. Fixed hand target in the estimated object frame, four static height bands, direct carry. Alternative release. Opposite orientation requires independent testing.')
        emit(out/'plan.json',plan)
        print('BASKET',tid,plan['key'],plan['orientation'],[round(float(z),3)for z in [plan['entry']['length_m'],plan['ingress']['length_m'],plan['distance_m'],plan['egress']['length_m']]],flush=True)
    emit(out/'summary.json',dict(task=tid,code=sha(Path(__file__)),sources=sha(paths/'summary.json'),options=screens,chosen=sha(out/'plan.json')if plans else None,physical_execution_authorized=False))
if __name__=='__main__':design(*(Path(x).resolve()for x in sys.argv[1:4]),sys.argv[4],int(sys.argv[5])if len(sys.argv)>5 else 2)
