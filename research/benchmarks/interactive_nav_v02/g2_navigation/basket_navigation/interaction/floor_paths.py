"""Geometry-only path refinement for each measured basket handoff.

Original plans and motion files remain immutable. No use of actor pose or
annotation data. New paths are additional, reproducible commands only.
"""
import math,json,copy
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from bk_staged import read, sha, head, masks, stamp, simple, point, line, valid, setup
from tile_routes2 import checked, refine_route, metrics, band_index, corner_clear, tile_wheel_offsets, quality
home=Path(__file__).resolve().parent
@lru_cache(maxsize=12)
def outlines(sid):
 src=home/'geodata'/(sid+'.npz');meta=read(src.with_suffix('.json'))
 assert sha(src)==meta['segments']
 with np.load(src)as z:rows=z['data']
 rows=rows[rows[:,6]>0]
 a=rows[:,:2];b=rows[:,3:5]
 result=[]
 for j in [0,1]:
  i=1-j
  long=(np.abs(a[:,i]-b[:,i])>.045)&(np.abs(a[:,j]-b[:,j])<.0025)
  raw=np.c_[(a[:,j]+b[:,j])*.5,np.minimum(a[:,i],b[:,i]),np.maximum(a[:,i],b[:,i])][long]
  groups=[]
  for coord,l,h in sorted(map(tuple,raw)):
   if not groups or coord-groups[-1][0]>.004:groups.append([coord,[],[]])
   groups[-1][1].append(coord);groups[-1][2].append((l,h))
  for first,spots,pairs in groups:
   x=round(.5*(max(spots)+min(spots)),5);ends=[]
   for l,h in sorted(pairs):
    if not ends or l>ends[-1][-1]+.004:ends.append([l,h])
    else:ends[-1][-1]=max(ends[-1][-1],h)
   result.extend([[j,x,*part]for part in ends])
 return result
def around(edges,way):
 low=np.min(way,0)-.85;high=np.max(way,0)+.85
 return [r for r in edges if low[r[0]]<=r[1]<=high[r[0]] and r[3]>=low[1-r[0]] and r[2]<=high[1-r[0]]]

def jsonable(obj):return json.loads(json.dumps(obj,allow_nan=False,default=lambda x:x.tolist()))
def ground(sid):
    meta=read(home/'geodata'/(sid+'.json'))
    return dict(static=meta['source'],segments=meta['segments'],projector=meta['code'],
        rugs=sha(home/'carpets.json'),selector=sha(Path(__file__)),router=sha(home/'tile_routes2.py'))

@lru_cache(maxsize=12)
def rugs(sid):
    polygons=read(home/'carpets.json').get(sid,[])
    result=[]
    for row in polygons:
        v=np.array(row['xy']);h=min(.07,float(row['z']))
        radius=math.sqrt(.07**2-(.07-h)**2+.020**2)
        edge=np.concatenate([np.linspace(a,b,2+int(math.dist(a,b)/.005)) for a,b in zip(v,np.roll(v,-1,axis=0))])
        result.append((cKDTree(edge),radius,v,h))
    return result

def ruggap(sid,wheelpoints):
    gap=np.full(len(wheelpoints),np.inf)
    for tree,radius,_,_ in rugs(sid):
        gap=np.minimum(gap,tree.query(wheelpoints,k=1,distance_upper_bound=radius+.15)[0]-radius)
    return gap
def along(points):
    return np.concatenate([np.linspace(a,b,2+int(math.dist(a,b)/.004)) for a,b in zip(points,points[1:])])
def rugmargin(sid,yaw,points):
    if not rugs(sid):return .15
    samples=along(points) if len(points)>1 else np.asarray(points);w=tile_wheel_offsets(yaw)
    return float(min(.15,ruggap(sid,(samples[:,None,:]+w[None,:,:]).reshape(-1,2)).min()))

def turn_score(sid,pts,yaw,target):
    """Sample rotation plus wheel contact clearance, original collision guard stays in force."""
    delta=head(target-yaw)
    offsets=np.concatenate([tile_wheel_offsets(a) for a in np.linspace(yaw,yaw+delta,1+max(3,math.ceil(abs(delta)/2.5)))])
    wp=(pts[:,None,:]+offsets[None,:,:]).reshape(-1,2)
    gap=np.minimum(.15,ruggap(sid,wp).reshape(len(pts),-1).min(1))
    danger=np.zeros(len(wp))
    for j,x,l,h in around(outlines(sid),pts):
        k=1-j
        perp=np.abs(wp[:,j]-x)
        distance=np.hypot(perp,np.maximum(0.,np.maximum(l-wp[:,k],wp[:,k]-h)))
        danger=np.maximum(danger,np.clip((.045-distance)/.025,0.,1.))
    return gap,danger.reshape(len(pts),-1).mean(1)

def step_edge(sid,start,yaw):
    positions=tile_wheel_offsets(yaw)+start
    for _,_,poly,h in rugs(sid):
        if not (.008<=h<=.0125):continue
        vertices=np.roll(poly,-1,axis=0)
        sign=np.sign(np.sum(poly[:,0]*vertices[:,1]-poly[:,1]*vertices[:,0]))
        for first,last in zip(poly,vertices):
            edge=last-first;length=np.linalg.norm(edge)
            if length<.75:continue
            tangent=edge/length;normal=sign*np.array([tangent[1],-tangent[0]])
            span=(positions-first)@tangent;depth=(positions-first)@normal
            if span.min()<.060 or span.max()>length-.060:continue
            if not (sum(depth<-.07)==2 and sum(depth>.07)==2):continue
            # Lateral descent is supported only with aligned wheel pairs.
            direction=np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw))])
            forward=float(normal@direction)
            if abs(forward)>.012 and forward<.99998:continue
            if abs(depth.min()-depth[depth<0].max())>.005:continue
            if not (.18<=-depth.min()<=(.35 if forward>.9 else .29)):continue
            return normal,tangent,span,length,h,float(-np.mean(depth[depth<0])),forward>.9

def remove_bends(way,mask,g,threshold,index):
    clear=distance_transform_edt(mask)*.03
    points=np.asarray(way);out=[points[0]];j=0
    while j<len(points)-1:
        next_idx=j+1
        for i in range(min(len(points)-1,j+16),j+1,-1):
            peak,risk=quality(index,points[j],points[i])
            if peak>.005:continue
            trial=checked([points[j],points[i]],mask,g,clear)
            if trial and trial['margin_m']+1.e-7>=threshold:
                next_idx=i;break
        out.append(points[next_idx]);j=next_idx
    return checked(out,mask,g,clear)

def safer_path(path,mask,g,yaw,sid):
    wp=np.array(path['waypoints']);parts=around(outlines(sid),wp);idx=band_index(parts,yaw,wp)
    prior=metrics(idx,wp);oldgap=rugmargin(sid,yaw,wp)
    report=dict(changed=False,before=prior,rug_before=oldgap)
    if prior['length_m']<.06:return path,report
    local=mask
    if oldgap<.012 and rugs(sid):
        # Only use a detour when the original endpoints remain valid.
        from refine_exit import viable
        lo=wp.min(0)-1.6;hi=wp.max(0)+1.6
        cells=np.argwhere(mask);xy=g+.03*cells[:,::-1]
        nearby=((xy>=lo)&(xy<=hi)).all(1);xy=xy[nearby];cells=cells[nearby]
        wheels=tile_wheel_offsets(yaw)
        gap=ruggap(sid,(xy[:,None,:]+wheels[None,:,:]).reshape(-1,2)).reshape(len(xy),4).min(1)
        for pad in (.04,.03):
            allowed=np.zeros_like(mask,dtype=bool)
            allowed[tuple(cells[gap>pad].T)]=True
            if not viable(allowed,point(g,wp[0]),point(g,wp[-1])):continue
            try:new=simple(g,allowed,wp[0],wp[-1])
            except (ValueError,AssertionError):continue
            if new['length_m']>prior['length_m']*1.7+.50:continue
            local=allowed;break
    if local is mask:new=path
    parts=around(outlines(sid),new['waypoints'])
    tune,log=refine_route(new,local,g,yaw,parts,rugs=read(home/'carpets.json').get(sid,[]))
    clear=distance_transform_edt(mask)*.03
    need=min(.06,float(path.get('margin_m',0.)))
    orig=checked(wp,mask,g,clear)
    if orig:need=min(need,orig['margin_m'])
    if tune is path and prior['max_risk']<.002:return path,report
    choices=[]
    for raw in [tune,new]:
        simplified=remove_bends(raw['waypoints'],local,g,need,band_index(parts,yaw,raw['waypoints']))
        for proposal in (raw,simplified):
            if proposal is None:continue
            x=checked(proposal['waypoints'],mask,g,clear)
            if not x or x['margin_m']+1.e-7<need:continue
            pts=x['waypoints']
            if not np.allclose(np.array(pts)[[0,-1]],wp[[0,-1]],atol=1.e-8):continue
            gap=rugmargin(sid,yaw,pts)
            if gap<min(oldgap,.015)-1.e-6:continue
            after=metrics(band_index(outlines(sid),yaw,pts),pts)
            if gap<.012 and gap<=oldgap+.005 and after['sum_risk']>=prior['sum_risk']-.001:continue
            if after['max_risk']>prior['max_risk']+.0001 or after['sum_risk']>prior['sum_risk']+.0001:continue
            if gap<=oldgap+.005 and after['sum_risk']>=prior['sum_risk']-.001:continue
            choices.append(((max(0.,.015-gap),after['max_risk'],after['sum_risk'],after['bends'],x['length_m']),x,after,gap))
    if not choices:return path,report
    _,result,after,gap=min(choices,key=lambda t:t[0])
    report.update(changed=True,after=after,rug_after=gap)
    return result,report

def relocate_turn(p,z):
    """When wheels straddle a step, translate in the current stance before yawing."""
    g=z['origin'];a=np.array(p['start']);sid=p['scene']
    yaw=math.degrees(p['yaw_rad']);hd=p['base_yaw_deg']
    crossing=step_edge(sid,a,yaw)
    if crossing is None or abs(head(hd-yaw))<8:return None
    normal,tangent,span,length,height,lip,fore=crossing
    first=z['first'];clear=distance_transform_edt(first)*.03
    joint=z['turn']&z['ingress']&first
    points=[];candidates=[]
    for shift in np.arange(-1.44,1.441,.06):
        if .015<abs(shift)<.09:continue
        if span.min()+shift<.080 or span.max()+shift>length-.080:continue
        pre=a+tangent*shift
        if not checked([a,pre],first,g,clear):continue
        for distance in np.arange(.63,1.171,.06):
            turn=pre+distance*normal;rc=point(g,turn)
            if min(rc)<0 or np.any(np.array(rc)>=joint.shape) or not joint[rc]:continue
            pts=[a,pre,turn] if abs(shift)>.015 else [a,turn]
            trial=checked(pts,first,g,clear)
            if not trial:continue
            points.append(turn);candidates.append((pre,trial))
    if not points:return None
    gap,risk=turn_score(sid,np.array(points),yaw,hd)
    risk=risk+.8*turn_bias(sid,np.array(points),yaw,hd)
    options=[]
    for i,(pre,entry) in enumerate(candidates):
        if gap[i]<.025:continue
        pts=entry['waypoints']
        idx=band_index(outlines(sid),yaw,pts)
        cost=metrics(idx,pts)
        if cost['max_risk']>.05:continue
        rough=entry['length_m']+math.dist(points[i],p['unfold_xy'])
        score=5*risk[i]+.04*rough-.15*min(.15,entry['margin_m'])+.45*cost['sum_risk']
        options.append((score,i))
    for _,i in sorted(options):
        pre,entry=candidates[i];turn=points[i]
        try:walk=simple(g,z['ingress'],turn,p['unfold_xy'])
        except (ValueError,AssertionError):continue
        if not checked(walk['waypoints'],z['ingress'],g,distance_transform_edt(z['ingress'])*.03):continue
        if rugmargin(sid,hd,walk['waypoints'])<.015:continue
        return dict(entry=entry,turn=turn.tolist(),ingress=walk,
                 descent=dict(edge_height_m=height,distance_to_lip_m=lip,turn_risk=float(risk[i]),turn_rug_clearance_m=float(gap[i]),
                              normal=normal.tolist(),fore=fore,speed=.40 if fore else .38,accel=.50,brake=1.35,brake_after=lip-.004,max_travel=lip+.103))
    return None

def before_routes(p,layerfile):
    """Compute immutable, reproducible controls for the *current* handoff."""
    assert sha(layerfile)==p['grid']
    setup()
    with np.load(layerfile) as f:z={k:f[k] for k in ('origin','first','turn','ingress','approach','opened','carry','arc','fold','expand')}
    sid=p['scene'];g=z['origin'];hd=p['base_yaw_deg'];start_yaw=math.degrees(p['yaw_rad'])
    update=None
    if not update:
        original=p['ingress']['waypoints']
        risk=rugmargin(sid,hd,original) if len(original)>1 else .15
        update=safe_ingress(p,z)
        if not update and risk<.008:update=lane_departure(p,z) or relocate_turn(p,z) or from_edge(p,z)
    if not update:update=turn_shift(p,z)
    if not update or 'descent' not in update:
        # A straight run across a raised starting patch can be necessary
        # even when the initial approach is short or the turn was relocated.
        for _,_,poly,h in rugs(sid):
            bases=np.asarray(p['start'])+tile_wheel_offsets(start_yaw)
            if .008<=h<=.015 and np.all((bases>poly.min(0))&(bases<poly.max(0))):
                if np.any(np.array(p['pick'])<poly.min(0)) or np.any(np.array(p['pick'])>poly.max(0)):
                    update=lane_departure(p,z) or update
    if update is None:update={}
    if 'descent' in update:
        update=extend_bay(p,z,update) or update
    reports={}
    for name,mask,angle in [('entry','first',start_yaw),('ingress','ingress',hd),('open_path','approach',hd)]:
        original=update.get(name,p[name])
        if name=='entry' and 'descent' in update:continue
        route,info=safer_path(original,z[mask],g,angle,sid)
        reroute=avoid_lips(route,z[mask],g,angle,sid)
        if reroute is not None:
            route=reroute;info.update(changed=True,detour=True)
        better=tile_precise(route,sid,angle,g,z[mask])
        if better:
            route,log=better;info.update(changed=True,field=log)
        if info['changed']:update[name]=route
        reports[name]=info
    last=guarded_approach(dict(p,**update),z,update.get('open_path',p['open_path']))
    if last:
        update.update(last[0]);reports['open_path']=last[1]
    # The loaded envelope and arm envelope must both clear a proposed
    # transport. Use the guarded length and bend budget in refine_route.
    src=p.get('carry_path',dict(waypoints=[p['pick'],p['drop']],length_m=math.dist(p['pick'],p['drop'])))
    route,info=safer_path(src,z['carry']&z['arc'],g,hd,sid)
    if not info['changed']:route=src
    better=tile_precise(route,sid,hd,g,z['carry']&z['arc'])
    if better:
        route,log=better;info.update(changed=True,field=log)
    if info['changed']:update['carry_path']=route
    reports['carry_path']=info
    return jsonable(dict(updates=update,reports=reports,grid=p['grid'],ground=ground(sid)))

def after_routes(p,layerfile,post,back):
    assert post['accepted'] and sha(layerfile)==p['grid']
    q=post['estimate']
    assert q['asset']==p['asset']=='basket_woven'
    setup()
    sid=p['scene'];hd=p['base_yaw_deg'];reports={};update={}
    if back['found']:
        with np.load(layerfile) as f:
            g=f['origin']
            anchor=settle_on_flat(sid,f,q,hd,back)
            if anchor:
                update.update(anchor);back=dict(back,**anchor)
            entries=[('exit','stowed','rest',hd),('to_fold','opened','arms',hd)]
            if 'exit_heading_deg' in p:entries.append(('after_turn','post_room','post_rest',p['exit_heading_deg']))
            guards=masks(q['yaw'],[f[e[2]] for e in entries],1,0.)
            for (key,layer,_,yaw),guard in zip(entries,guards):
                mask=stamp(f[layer],guard,g,q['xy'])
                path,info=safer_path(back[key],mask,g,yaw,sid)
                reroute=avoid_lips(path,mask,g,yaw,sid)
                if reroute is not None:
                    path=reroute;info.update(changed=True,detour=True)
                better=tile_precise(path,sid,yaw,g,mask)
                if better:
                    path,log=better;info.update(changed=True,field=log)
                if info['changed']:update[key]=path
                reports[key]=info
    return jsonable(dict(updates=update,reports=reports,grid=p['grid'],ground=ground(sid)))

INTENDED={'lower','pinch','lift','hold','carry','lower_load','release','raise_hands'}
def strict_fault(phase,a,b,xyz,n,target):
    """Match stage audit for contacts above the original 0.001 Ns threshold."""
    if 'wheel' in a and a.endswith('_link2') and b.startswith('/World/Environment/') and abs(n[2])>.70 and xyz[2]<.08:
        return None if abs(n[2])>.90 and abs(xyz[2])<.05 else 'strict_wheel_extra'
    if b.startswith(target) and a.startswith('/robot/gripper_') and a.endswith('_link4'):
        return None if phase in INTENDED else 'finger_wrong_phase'
    return 'other'

def turn_bias(sid,pts,yaw,target):
    """Estimate rolling vs. sliding contact while yawing, including all wheels."""
    delta=head(target-yaw)
    offsets=np.concatenate([tile_wheel_offsets(a) for a in np.linspace(yaw,yaw+delta,1+max(4,math.ceil(abs(delta)/1.5)))])
    position=pts[:,None,:]+offsets[None,:,:]
    danger=np.zeros(position.shape[:2])
    for j,x,l,h in around(outlines(sid),pts):
        k=1-j
        dist=np.hypot(position[:,:,j]-x,np.maximum(0.,np.maximum(l-position[:,:,k],position[:,:,k]-h)))
        across=np.abs(offsets[:,k])/math.hypot(.23,.218)
        danger=np.maximum(danger,np.clip((.038-dist)/.016,0.,1.)*(1-.77*across)**2)
    return danger.max(1)+2.*danger.mean(1)

def turn_shift(p,z):
    hd=p['base_yaw_deg'];yaw=math.degrees(p['yaw_rad']);g=z['origin'];sid=p['scene']
    if abs(head(hd-yaw))<1.:return {}
    old=np.array(p['turn']);pri=turn_bias(sid,old[None,:],yaw,hd)[0]
    old_gap=turn_score(sid,old[None,:],yaw,hd)[0][0]
    if pri<.14 and old_gap>=.025:return {}
    joint=z['first']&z['turn']&z['ingress']
    space=distance_transform_edt(joint)*.03
    cells=np.argwhere(joint);pts=g+.03*cells[:,::-1]
    ds=np.linalg.norm(pts-old,axis=1)
    use=(ds<=.315)&(ds>=.045)&(space[tuple(cells.T)]>=min(.060,space[point(g,old)])-1.e-6)
    pts=pts[use];ds=ds[use]
    if not len(pts):return {}
    gap,base_risk=turn_score(sid,pts,yaw,hd)
    risk=turn_bias(sid,pts,yaw,hd)
    cost=.22*ds+risk+.18*base_risk
    inputs=[]
    for name,layer,angle in [('entry','first',yaw),('ingress','ingress',hd)]:
        path=p[name]
        idx=band_index(outlines(sid),angle,path['waypoints'])
        first=np.asarray(path['waypoints'])
        inputs.append((name,first,z[layer],angle,idx,metrics(idx,first),distance_transform_edt(z[layer])*.03,rugmargin(sid,angle,first)))
    best=None
    for k in np.argsort(cost,kind='stable')[:55]:
        if gap[k]<.026:continue
        if risk[k]>pri-.08 and old_gap>=.025:continue
        if best and cost[k]>=best[0]:break
        new_turn=pts[k]
        total=cost[k];commands={}
        for name,first,mask,angle,idx,prior,clear,oldgap in inputs:
            x=first.copy()
            x[-1 if name=='entry' else 0]=new_turn
            cand=None
            for path in (x[[0,-1]],x):
                info=metrics(idx,path)
                if info['max_risk']>prior['max_risk']+.001 or info['sum_risk']>prior['sum_risk']+.001:continue
                if rugmargin(sid,angle,path)<min(.022,oldgap)-.00001:continue
                trial=checked(path,mask,g,clear)
                if not trial:continue
                need=min(.060,float(p[name].get('margin_m',.03)))
                if trial['margin_m']<need-1.e-6:continue
                cand=trial;break
            if cand is None:break
            total+=.15*max(0.,cand['length_m']-prior['length_m'])
            commands[name]=cand
        if len(commands)==2 and (not best or total<best[0]):best=(total,dict(commands,turn=new_turn.tolist()))
    return best[1] if best else {}

def lane_pass(start,stop,axis,idx):
    """Try diagonal transitions onto a midway line between neighboring seams.
    A narrow corridor can be clear between, but not on, 3 cm grid centers.
    All candidate lines are then checked against the same discrete masks.
    """
    j=1-axis
    extent=abs(start[axis]-stop[axis]);sign=np.sign(stop[axis]-start[axis])
    spans=idx[j];lo,hi=sorted([start[j],stop[j]])
    left,right=sorted([start[axis],stop[axis]])
    if not len(spans) or extent<.08:return
    x,l,h=spans.T
    planes=np.unique(x[(x>lo-.28)&(x<hi+.28)&(l<right+.025)&(h>left-.025)])
    lanes=[start[j],stop[j]]
    lanes.extend((a+b)/2. for a,b in zip(planes,planes[1:]) if b-a>.060)
    lanes.extend(x+d for x in planes for d in (-.044,.044))
    used=set()
    for lane in sorted(lanes,key=lambda x:(min(abs(start[j]-x),abs(stop[j]-x)),x)):
        if not lo-.18<lane<hi+.18:continue
        if min([abs(lane-k) for k in used],default=1.)<.002:continue
        used.add(lane);d1=abs(lane-start[j]);d2=abs(lane-stop[j])
        if 0<min(d1,d2)<.021:continue
        for a in [1.,0.] if d1>.01 else [0.]:
            for b in [1.,1.13,0.] if d2>.01 else [0.]:
                if extent-a*d1-b*d2<.04:continue
                path=[start]
                if d1>.01:
                    v=start.copy();v[j]=lane;v[axis]+=sign*a*d1;path.append(v)
                if d2>.01:
                    v=stop.copy();v[j]=lane;v[axis]-=sign*b*d2;path.append(v)
                path.append(stop)
                yield np.array(path)

def guarded_approach(p,z,prior):
    """Accelerate neither the fingers nor the docking maneuver. Allow the
    last straight section to start closer to the target *along* the existing
    checked line, only if the additional part clears the stricter full open mask.
    """
    sid=p['scene'];hd=p['base_yaw_deg'];g=z['origin']
    here=np.array(prior['waypoints'][0]);stand=np.array(p['stand']);pick=np.array(p['pick'])
    axis=int(np.argmax(np.abs(here-stand)))
    idx=band_index(outlines(sid),hd,list(prior['waypoints'])+[pick.tolist()])
    old=metrics(idx,prior['waypoints']);dock=quality(idx,stand,pick);nominal=math.dist(stand,pick)
    if nominal<.095 or max(old['max_risk'],dock[0])<.05:return None
    old_clearance=rugmargin(sid,hd,list(prior['waypoints'])+[pick.tolist()])
    if old_clearance<.018:return None
    old_cost=old['sum_risk']+dock[1]
    mask=z['approach'];clear=distance_transform_edt(mask)*.03
    final=z['opened'];final_clear=distance_transform_edt(final)*.03
    threshold=min(.060,float(prior.get('margin_m',.03)));best=None
    for d in ([nominal]+[v for v in (.15,.12,.105,.096,.093) if v<nominal-.01] if dock[0]>.04 else [nominal]):
        end=pick+(stand-pick)*d/nominal
        if not checked([end,pick],final,g,final_clear):continue
        if not checked([stand,end],mask,g,clear):continue
        terminal=quality(idx,end,pick)
        if terminal[0]>dock[0]+1.e-7 or terminal[1]>dock[1]+1.e-7:continue
        for candidate in lane_pass(here,end,axis,idx):
            cost=metrics(idx,candidate)
            if cost['max_risk']>old['max_risk']+1.e-7 or cost['sum_risk']>old['sum_risk']+1.e-7:continue
            if cost['length_m']+d>old['length_m']+nominal+.16:continue
            if cost['sum_risk']+terminal[1]>old_cost-.02:continue
            bends=[corner_clear(idx,r) for r in candidate[1:-1]]
            if min(bends,default=1.)<.029:continue
            turncost=sum(max(0.,.035-w)*8 for w in bends)
            score=cost['sum_risk']+terminal[1]+turncost+.023*cost['bends']+.15*(cost['length_m']+nominal-d)
            if best and score>=best[0]:continue
            record=checked(candidate,mask,g,clear)
            if not record or record['margin_m']<threshold-1.e-6:continue
            gap=rugmargin(sid,hd,record['waypoints']+[pick.tolist()])
            if gap<min(.025,old_clearance)-1.e-6:continue
            best=score,dict(open_path=record,stand=end.tolist()),dict(changed=True,before=old,after=cost,
                dock_before=dock,dock_after=terminal,initial_straight_m=nominal,final_straight_m=d,
                rug_before=old_clearance,rug_after=gap)
    return best[1:] if best else None


"""Derive a paired-wheel descent from measured geometry when a rug splits the wheelbase."""
def from_edge(p,z):
    sid=p['scene']; yaw=math.degrees(p['yaw_rad']);hd=p['base_yaw_deg']
    a=np.asarray(p['start']);g=z['origin']
    start=tile_wheel_offsets(yaw)+a
    first=z['first'];joint=first&z['turn']&z['ingress']
    options=[];clear=distance_transform_edt(first)*.03
    for _,_,poly,h in rugs(sid):
        if not .008<=h<=.015:continue
        delta=np.roll(poly,-1,axis=0)
        sign=np.sign(np.sum(poly[:,0]*delta[:,1]-poly[:,1]*delta[:,0]))
        for u,v in zip(poly,delta):
            length=math.dist(u,v)
            if length<.72:continue
            tangent=(v-u)/length;normal=sign*np.array([tangent[1],-tangent[0]])
            depth=(start-u)@normal;span=(start-u)@tangent
            if span.min()<.04 or span.max()>length-.04:continue
            if sum(depth<-.005)!=2 or sum(depth>.03)!=2:continue
            if np.ptp(depth[depth<0])>.006:continue
            unit=np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw))])
            if min(abs(unit@normal),1-abs(unit@normal))>.002:continue
            # Bring the inner pair back from the edge to make room for acceleration.
            gap=-depth[depth<0].mean()
            lip=max(.172,gap)
            if lip>.34:continue
            pre=a-(lip-gap)*normal
            for distance in np.arange(.105,1.22,.06):
                turn=a+(gap+distance)*normal
                q=point(g,turn)
                if min(q)<0 or np.any(np.array(q)>=joint.shape) or not joint[q]:continue
                trial=checked([a,pre,turn] if math.dist(a,pre)>.002 else [a,turn],first,g,clear)
                if not trial:continue
                gaps,danger=turn_score(sid,turn[None,:],yaw,hd)
                if gaps[0]<.016:continue
                merit=math.dist(turn,p['unfold_xy'])+.24*distance+danger[0]*5.-.8*min(gaps[0],.1)
                item=dict(normal=normal.tolist(),edge_height_m=h,distance_to_lip_m=lip,fore=bool(abs(unit@normal)>.9),
                    speed=.39,accel=.50,brake=1.35,brake_after=lip-.004,max_travel=lip+.103)
                options.append((merit,turn,trial,item))
    for merit,turn,trial,item in sorted(options,key=lambda x:x[0]):
        try:walk=simple(g,z['ingress'],turn,p['unfold_xy'])
        except (ValueError,AssertionError):continue
        if not checked(walk['waypoints'],z['ingress'],g,distance_transform_edt(z['ingress'])*.03):continue
        return dict(entry=trial,turn=turn.tolist(),ingress=walk,descent=item)
    return None

def safe_ingress(p,z):
    """Try alternative turns when the original line crosses a rug."""
    sid=p['scene'];g=z['origin'];yaw=math.degrees(p['yaw_rad']);hd=p['base_yaw_deg']
    a=np.asarray(p['start']);target=np.asarray(p['unfold_xy'])
    if math.dist(a,target)<.1 or not rugs(sid):return
    if min(rugmargin(sid,hd,p['ingress']['waypoints']),rugmargin(sid,yaw,p['entry']['waypoints']))>.015:return
    def erode(mask,angle):
        allowed=mask.copy()
        cells=np.argwhere(mask)
        xy=g+.03*cells[:,::-1]
        wheels=tile_wheel_offsets(angle)
        gap=ruggap(sid,(xy[:,None,:]+wheels[None,:,:]).reshape(-1,2)).reshape(len(xy),4).min(1)
        allowed[tuple(cells[gap<.023].T)]=False
        return allowed
    from bk_staged import component
    first=erode(z['first'],yaw)
    ingress=erode(z['ingress'],hd)
    i=point(g,a);j=point(g,target)
    if not (first[i] and ingress[j]):return
    subset=component(first,i)&component(ingress,j)&z['turn']
    cells=np.argwhere(subset)
    if not len(cells):return
    xy=g+.03*cells[:,::-1];prior=np.asarray(p['turn'])
    cost=np.linalg.norm(xy-a,axis=1)+np.linalg.norm(xy-target,axis=1)+.1*np.linalg.norm(xy-prior,axis=1)
    order=cost.argsort()[:200];xy=xy[order]
    gap,risk=turn_score(sid,xy,yaw,hd)
    for k in np.argsort(cost[order]+risk*2-np.minimum(.1,gap)):
        if gap[k]<.015:continue
        turn=xy[k]
        try:
            x=simple(g,first,a,turn); y=simple(g,ingress,turn,target)
        except (ValueError,AssertionError):continue
        if min(rugmargin(sid,yaw,x['waypoints']),rugmargin(sid,hd,y['waypoints']))>.006:
            return dict(entry=x,turn=turn.tolist(),ingress=y)


"""Choose a straight departure while supported by two different floor heights."""
def lane_departure(p,z,wide=False):
    g=z['origin'];a=np.array(p['start']);sid=p['scene']
    angle=math.degrees(p['yaw_rad']);hd=p['base_yaw_deg']
    units=tile_wheel_offsets(angle)
    axis=np.array([math.cos(p['yaw_rad']),math.sin(p['yaw_rad'])])
    valid_turn=z['first']&z['turn']&z['ingress']
    clear=distance_transform_edt(z['first'])*.03
    options=[]
    for _,_,poly,h in rugs(sid):
        if not .008<=h<=.015:continue
        lo=poly.min(0);hi=poly.max(0)
        if np.any(a<lo-.38) or np.any(a>hi+.38):continue
        def inside(pts):return np.all((pts>lo)&(pts<hi),axis=-1)
        contact=inside(a+units)
        if contact.sum() not in (2,4):continue
        # Choose an axis-aligned run whose supporting wheels leave the rug once.
        directions=(axis,-axis,axis[::-1]*[-1,1],axis[::-1]*[1,-1])
        crab=np.max(abs(axis))<.99999
        if crab:directions=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        for u in directions:
            if np.max(abs(u))<.99999:continue
            v=u[::-1]*[-1,1]
            k=int(abs(u).argmax())
            lateral_shifts=[0.,-.03,.03,-.06,.06,-.09,.09]
            if wide:lateral_shifts=[q*i for q in np.arange(.12,1.21,.09) for i in [-1.,1.]]
            for side in lateral_shifts:
                start=a+v*side
                wheels=start+units
                if not np.array_equal(contact,inside(wheels)):continue
                if wide and any(not np.array_equal(contact,inside(a+v*side*t+units)) for t in np.arange(.05,1.,.05)):continue
                dist=((hi[k] if u[k]>0 else lo[k])-wheels[:,k])/u[k]
                lip=dist[contact].max()
                if lip<.005 or lip>3.:continue
                # Never drive non-supporting wheels up onto the same rug.
                if any(np.any(inside(wheels[~contact]+u*dist)) for dist in np.linspace(0.,lip,20)):continue
                # Make room for a smooth departure and a straight braking segment.
                runup=max(0.,.19-dist[contact].min())
                for back in sorted(set([runup,min(runup,.09),min(runup,.06),0.]),reverse=True):
                    pre=start-u*back
                    if not np.array_equal(contact,inside(pre+units)):continue
                    reach=lip+back
                    if reach<.091:continue
                    for brake in [.115,.087,.15,.21,.30,.42,.54,.72,.90,1.08]:
                        end=pre+u*(reach+brake)
                        cell=point(g,end)
                        if min(cell)<0 or np.any(np.array(cell)>=valid_turn.shape) or not valid_turn[cell]:continue
                        points=[a]
                        if abs(side)>.001:points.append(start)
                        if back>.001:points.append(pre)
                        points.append(end)
                        path=checked(points,z['first'],g,clear)
                        if not path:continue
                        if not np.allclose(path['waypoints'][-2],pre):continue
                        gap,danger=turn_score(sid,end[None,:],angle,hd)
                        if gap[0]<.012:continue
                        # Avoid a lane grazing the long edge before leaving.
                        j=1-k
                        lateral=min(np.min(abs(wheels[:,j]-lo[j])),np.min(abs(wheels[:,j]-hi[j])))
                        cost=math.dist(end,p['unfold_xy'])+.42*path['length_m']+.90*max(0.,lip-.4)+2*danger[0]+7.5*abs(side)+8*max(.06-lateral,0.)+5*max(.174-reach,0.)
                        speed=min(.4,math.sqrt(.98*(reach-.003)))
                        cfg=dict(normal=u.tolist(),fore=bool(abs(u@axis)>.999),edge_height_m=h,distance_to_lip_m=reach,
                                 crab=bool(crab),regulate=bool(crab or reach>.43),speed=speed,accel=.50,brake=1.35,brake_after=reach-.004+max(0.,.056-speed**2/(2*1.35)),max_travel=reach+.103)
                        options.append((float(cost),end,path,cfg))
    for cost,end,path,cfg in sorted(options,key=lambda x:x[0])[:28]:
        try:walk=simple(g,z['ingress'],end,p['unfold_xy'])
        except (AssertionError,ValueError):continue
        if not checked(walk['waypoints'],z['ingress'],g,distance_transform_edt(z['ingress'])*.03):continue
        return dict(entry=path,turn=end.tolist(),ingress=walk,descent=cfg)
    if not wide:return lane_departure(p,z,True)


def extend_bay(p,z,u):
    # Do not put the robot on a step to unfold its arms. Recompute a
    # deployment bay reachable with the same floor support as the grasp.
    from bk_staged import component
    g=z['origin'];sid=p['scene'];hd=p['base_yaw_deg']
    turn=u['turn'];target=p['stand'];site=p['unfold_xy']
    if min(rugmargin(sid,hd,u['ingress']['waypoints']),rugmargin(sid,hd,p['open_path']['waypoints']))>.010:return

    guard=masks(p['object_yaw_deg'],[z['expand']],1,0.)[0]
    bay=stamp(z['fold'],guard,g,p['expected_xy'])
    def flat(m):
        cells=np.argwhere(m);xy=g+.03*cells[:,::-1]
        w=tile_wheel_offsets(hd)
        gap=ruggap(sid,(xy[:,None,:]+w[None,:,:]).reshape(-1,2)).reshape(len(xy),4).min(1)
        f=np.zeros_like(m)
        f[tuple(cells[gap>.019].T)]=True
        return f
    closed=flat(z['ingress']);opened=flat(z['approach'])
    a=point(g,turn);b=point(g,target)
    if not (closed[a] and opened[b]):return
    region=component(closed,a)&component(opened,b)&bay
    pts=g+np.argwhere(region)[:,::-1]*.03
    if not len(pts):return
    rank=np.linalg.norm(pts-target,axis=1)+.25*np.linalg.norm(pts-turn,axis=1)-.45*np.minimum(.15,distance_transform_edt(region)[region]*.03)
    for q in pts[rank.argsort()[:6]]:
        try:
            x=simple(g,closed,turn,q);y=simple(g,opened,q,target)
        except (ValueError,AssertionError):continue
        if min(rugmargin(sid,hd,x['waypoints']),rugmargin(sid,hd,y['waypoints']))<.008:continue
        return dict(u,ingress=x,unfold_xy=q.tolist(),open_path=y)

def protected(sid,g,m,yaw,pad):
    v=np.argwhere(m);xy=g+v[:,::-1]*.03
    pts=xy[:,None,:]+tile_wheel_offsets(yaw)[None,:,:]
    gap=ruggap(sid,pts.reshape(-1,2)).reshape(-1,4).min(1)
    out=m.copy()
    out[tuple(v[gap<pad].T)]=False
    return out

def avoid_lips(path,mask,g,yaw,sid):
    # Prioritize avoiding a vertical face over minimizing the number
    # of shallow ground seams. Validate the returned lines continuously.
    from bk_staged import component
    wp=np.array(path['waypoints'])
    if not rugs(sid) or rugmargin(sid,yaw,wp)>.013:return
    clear=distance_transform_edt(mask)*.03
    a=point(g,wp[0]);b=point(g,wp[-1])
    for gap in (.035,.021,.012,.007):
        m=protected(sid,g,mask,yaw,gap)
        if not component(m,a)[b]:continue
        try:q=simple(g,m,wp[0],wp[-1])
        except (AssertionError,ValueError):continue
        result,info=safer_path(q,m,g,yaw,sid)
        for trial in (result,q):
            w=trial['waypoints']
            if rugmargin(sid,yaw,w)<.003:continue
            verified=checked(w,mask,g,clear)
            if verified:return verified
    return None

def travel_field(sid,yaw,g,mask,wp):
    """Map raw projected support boundaries, including diagonal mesh splits.
    Track all four tyre paths, not only the chassis centre."""
    import cv2
    coords=np.rint((wp-g)/.03).astype(int)
    low=np.maximum(0,coords.min(0)-24)
    high=np.minimum(mask.shape[::-1],coords.max(0)+25)
    sub=np.s_[low[1]:high[1],low[0]:high[0]]
    shape=np.array(mask[sub].shape);origin=g+low*.03
    with np.load(home/'geodata'/(sid+'.npz')) as archive:data=archive['data']
    p=data[:,:2];q=data[:,3:5]
    ok=((np.maximum(p,q)>origin-.45)&(np.minimum(p,q)<g+high*.03+.45)).all(1)
    p=p[ok];q=q[ok];shift=q-p
    # Quantize tangent into 8 undirected bins for the vectorized lattice.
    angles=np.rint(np.arctan2(shift[:,1],shift[:,0])*8/np.pi).astype(int)%8
    grids=np.zeros((9,*(shape*4+32)),'u1')
    for center in tile_wheel_offsets(yaw):
        a=np.rint((p-center-origin)/.0075).astype('i4')+16
        b=np.rint((q-center-origin)/.0075).astype('i4')+16
        for x,y,j in zip(a,b,angles):
            cv2.line(grids[j],x,y,1)
        for xy in [a,b]:
            v=xy[((xy>=0)&(xy<grids.shape[:0:-1])).all(1)]
            grids[8,v[:,1],v[:,0]]=1
    cost=np.stack([cv2.distanceTransform(1-field,cv2.DIST_L2,5)[16:-16:4,16:-16:4]*.0075 for field in grids])
    edge=np.clip((.038-cost[:8])/.019,0.,1.)
    vertex=np.clip((.035-cost[8])/.021,0.,1.)
    angle=np.arange(8)*np.pi/8
    def risk(a):
        across=np.abs(np.sin(a-angle))
        coeff=np.maximum(0.,1.-across/.77)**1.4
        return (edge*coeff[:,None,None]).max(0)+vertex*.42
    return sub,origin,edge.max(0),vertex,risk

def tile_precise(route,sid,yaw,g,mask):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    w=np.array(route['waypoints'])
    if len(w)<2 or route['length_m']<.22 or rugmargin(sid,yaw,w)<.002:return
    sub,origin,penalty,vertex,risk=travel_field(sid,yaw,g,mask,w)
    shape=mask[sub].shape
    def cell(q):return np.rint((q-origin)/.03).astype(int)[...,::-1]
    riskmap=[risk(a*np.pi/8.) for a in range(8)]
    def loss(pts):
        total=0.;peak=0.
        for a,b in zip(pts,pts[1:]):
            d=b-a;length=math.hypot(*d)
            if length<.00001:continue
            angle=int(round(math.atan2(d[1],d[0])*8/np.pi))%8
            path=cell(np.linspace(a,b,2+math.ceil(length/.015)))
            s=riskmap[angle][tuple(path.T)]
            total+=length*(1.+14.*s.mean())
            peak=max(peak,float(s.max()))
        if len(pts)>2:
            j=tuple(cell(pts[1:-1]).T)
            total+=.27*(len(pts)-2)+.73*penalty[j].sum()+.16*vertex[j].sum()
            peak=max(peak,float(penalty[j].max()))
        return total,peak
    old,peak=loss(w)
    if peak<.39 and old<route['length_m']*1.30+.28:return
    clear=distance_transform_edt(mask)*.03
    prior=checked(w,mask,g,clear)
    need=min(.06,prior['margin_m'] if prior else .03)
    free=mask[sub]&(clear[sub]+1e-7>=need)
    if rugs(sid):
        safe=protected(sid,origin,free,yaw,min(.016,rugmargin(sid,yaw,w)-.001))
        free=safe
    ids=np.full(shape,-1,'i4');n=int(free.sum())
    ids[free]=np.arange(n);indices=np.arange(n)
    start,end=ids[tuple(cell(w[[0,-1]]).T)]
    if min(start,end)<0 or start==end or n>120000:return
    yy,xx=np.where(free)
    points=origin+.03*np.c_[xx,yy]
    turn=.27+.73*penalty[free]+.16*vertex[free]
    links=[];cols=[];weights=[]
    dc=clear[sub][free]
    for k,(x,y) in enumerate(((1,0),(1,1),(0,1),(-1,1)),1):
        y1=yy+y;x1=xx+x
        a=np.flatnonzero((y1>=0)&(x1>=0)&(y1<shape[0])&(x1<shape[1]))
        a=a[free[y1[a],x1[a]]&free[y1[a],xx[a]]&free[yy[a],x1[a]]]
        b=ids[y1[a],x1[a]]
        cost=riskmap[2*(k-1)][free]
        d=.03*math.hypot(x,y)
        travel=d*(1.+14.*np.maximum(cost[a],cost[b])+.25*np.clip((.16-np.minimum(dc[a],dc[b]))/.10,0.,1.))
        links.extend([a+n*k,indices]);cols.extend([b+n*k,indices+n*k]);weights.extend([travel,turn*.5])
    graph=coo_matrix((np.concatenate(weights),(np.concatenate(links),np.concatenate(cols))),shape=(5*n,5*n)).tocsr()
    dist,parent=dijkstra(graph,indices=int(start),directed=False,return_predecessors=True)
    if not np.isfinite(dist[end]):return
    path=[int(end)]
    j=int(end)
    while j!=start:
        j=int(parent[j])
        if j<0:return
        if j<n:path.append(j)
    alt=points[path[::-1]]
    alt[[0,-1]]=w[[0,-1]]
    if len(alt)>len(w)+7:return
    result=checked(alt,mask,g,clear)
    if result is None or result['length_m']>route['length_m']*1.40+.12:return
    if rugmargin(sid,yaw,alt)<min(.006,rugmargin(sid,yaw,w)):return
    value,peak2=loss(alt)
    if value>=old-.06 or peak2>max(.64,peak+.15):return
    return result,dict(prior=float(old),cost=float(value),peak=peak,proposed=peak2)


def settle_on_flat(sid,f,q,hd,back):
    from bk_staged import component
    g=f['origin'];at=back['fold_xy'];target=back['exit']['waypoints'][-1]
    idx=band_index(outlines(sid),hd,np.asarray([at,target]))
    if corner_clear(idx,np.array(at))>.033 and rugmargin(sid,hd,[at])>.012:return
    guards=masks(q['yaw'],[f[key] for key in ('arms','expand','rest')],1,0.)
    opened,fold,stowed=[stamp(f[l],guard,g,q['xy']) for l,guard in zip(('opened','fold','stowed'),guards)]
    a=back['retreat']
    region=component(opened,point(g,a))&component(stowed,point(g,target))&fold
    ids=np.argwhere(region);pts=g+.03*ids[:,::-1]
    dc=distance_transform_edt(region)[region]*.03
    merit=np.linalg.norm(pts-at,axis=1)+.4*np.linalg.norm(pts-a,axis=1)-.34*np.minimum(.16,dc)
    for b in pts[np.argsort(merit)[:100]]:
        if math.dist(b,at)>.36 or corner_clear(idx,b)<.038 or rugmargin(sid,hd,[b])<.014:continue
        try:
            x=simple(g,opened,a,b);y=simple(g,stowed,b,target)
        except (AssertionError,ValueError):continue
        if x['length_m']>back['to_fold']['length_m']+.55 or y['length_m']>back['exit']['length_m']+.80:continue
        if rugmargin(sid,hd,x['waypoints'])<min(.006,rugmargin(sid,hd,back['to_fold']['waypoints'])):continue
        if rugmargin(sid,hd,y['waypoints'])<min(.006,rugmargin(sid,hd,back['exit']['waypoints'])):continue
        return dict(fold_xy=b.tolist(),to_fold=x,exit=y)
