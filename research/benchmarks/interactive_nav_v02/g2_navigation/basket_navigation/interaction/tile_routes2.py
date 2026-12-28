"""Wheel-aware bend selection for already feasible passes.

Only static floor geometry, the planned yaw and the existing occupancy mask
enter this module. Never changes start/end poses, admissible cells or contacts.
Public functions: refine_route(), refine_exit(). Coordinates are in metres.
"""
import math,numpy as np
from scipy.ndimage import distance_transform_edt

def tile_wheel_offsets(yaw):
    a=np.deg2rad(yaw);c,s=np.cos(a),np.sin(a)
    return np.array([[.23,.218],[.23,-.218],[-.23,.218],[-.23,-.218]])@np.array([[c,s],[-s,c]])

def band_index(segments,yaw,waypoints):
    # Vertical and horizontal line segments, within the swept corridor.
    wp=np.asarray(waypoints);bot=wp.min(0)-.8;top=wp.max(0)+.8
    edges=np.asarray(segments,dtype=float).reshape(-1,4)
    axis=edges[:,0].astype(int)
    edges=edges[(edges[:,1]>=bot[axis])&(edges[:,1]<=top[axis])&
                (edges[:,3]>=bot[1-axis])&(edges[:,2]<=top[1-axis])]
    loci=[]
    for j in (0,1):
        # A seam occupied by a wheel is represented in the base frame.
        # Each row stores normal coordinate, tangent lower and upper bound.
        i=1-j;rows=edges[edges[:,0]==j,1:]
        planes=np.unique((rows[None,:,:]-tile_wheel_offsets(yaw)[:,None,[j,i,i]]).reshape(-1,3).round(6),axis=0)
        loci.append(planes)
    return loci

def quality(index,a,b):
    # 20 mm half-tread, +/-12 mm contact/steering envelope, 4 mm
    # path-following allowance. Grazing across a seam is penalized;
    # paths perpendicular to an edge are preferred.
    step=b-a;length=math.hypot(*step)
    if length<1.e-7:return (0.,0.)
    risk=0.;peak=0.
    for j,rows in enumerate(index):
        if not len(rows):continue
        i=1-j;across=abs(step[j])/length
        if across>=.695:continue
        lo=np.minimum(a,b);hi=np.maximum(a,b)
        x,l,h=rows.T
        hit=(x>lo[j]-.036)&(x<hi[j]+.036)&(h>lo[i]-.036)&(l<hi[i]+.036)
        if not hit.any():continue
        x,l,h=x[hit],l[hit],h[hit]
        k=step[j]/step[i]
        ya=a[j]+k*(np.maximum(l-.027,lo[i])-a[i])
        yb=a[j]+k*(np.minimum(h+.027,hi[i])-a[i])
        sep=np.maximum(np.minimum(ya,yb)-x,x-np.maximum(ya,yb))
        danger=np.clip((.036-sep)/.009,0.,1.)*(1.-across/.695)**1.4
        peak=max(peak,float(danger.max(initial=0.)))
        risk+=float(danger.sum())
    return peak,risk

def corner_clear(index,p):
    d=.1
    for j,rows in enumerate(index):
        i=1-j
        if not len(rows):continue
        x,l,h=rows.T
        gap=np.hypot(np.abs(x-p[j]),np.maximum(0.,np.maximum(l-p[i],p[i]-h)))
        d=min(d,float(gap.min()))
    return d

def validate_line(a,b,mask,g,clear,perturb=.006):
    # Preserve every cell of the local supercover, checking the adjacent
    # diagonal cells as in v1_robustslide.valid. Also test shifted parallels.
    from v1_robustslide import valid
    m=max(5,1+int(math.ceil(math.dist(a,b)/.002)))
    seq=np.linspace(a,b,m);margin=10.
    for dx,dy in [(0,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
        rc=np.rint((seq+np.array([dx,dy])*perturb-g)/.03).astype(int)[:,::-1]
        if np.any(rc<0) or np.any(rc>=np.asarray(mask.shape)):return None
        if not valid(mask,rc):return None
        if dx==dy==0:
            center=rc
            margin=float(clear[tuple(rc.T)].min())
    return center,margin

def checked(wp,mask,g,clear):
    wp=np.asarray(wp)
    if len(wp)<2:return None
    lines=[];min_d=10.
    for a,b in zip(wp[:-1],wp[1:]):
        r=validate_line(a,b,mask,g,clear)
        if r is None:return None
        lines.append(r[0]);min_d=min(min_d,r[1])
    rc=np.vstack(lines)
    rc=rc[np.r_[True,np.any(np.diff(rc,axis=0)!=0,axis=1)]]
    return dict(length_m=float(np.linalg.norm(np.diff(wp,axis=0),axis=1).sum()),waypoints=wp.tolist(),
                path=(g+.03*rc[:,::-1]).round(6).tolist(),margin_m=min_d)

def metrics(index,points):
    w=np.asarray(points)
    costs=[quality(index,a,b)for a,b in zip(w[:-1],w[1:])]
    return dict(max_risk=max((v for v,u in costs),default=0.),
                sum_risk=sum(u for v,u in costs),
                length_m=float(np.linalg.norm(np.diff(w,axis=0),axis=1).sum()),
                bends=max(0,len(w)-2))

def tile_local_bends(route,mask,origin,yaw,edges,active=None,protect=0,allow_direct=True):
    # Resolve only flagged passes, preferring a shortcut when it improves
    # both seam geometry and turn count inside the existing grid mask.
    wp=np.asarray(route['waypoints']);g=np.asarray(origin)
    index=band_index(edges,yaw,wp)
    prior=metrics(index,wp)
    audit=dict(changed=False,prior=prior)
    if len(wp)<2 or prior['max_risk']<.002:return route,audit
    clear=distance_transform_edt(mask)*.03
    initial=checked(wp,mask,g,clear)
    need=min(.06,float(route.get('margin_m',0.)))
    if initial:need=min(need,initial['margin_m'])
    def ok(path):
        rec=checked(path,mask,g,clear)
        return rec is not None and rec['margin_m']+1.e-7>=need
    if allow_direct and not protect:
        straight=wp[[0,-1]]
        candidate=metrics(index,straight)
        if candidate['max_risk']<.001 and ok(straight):
            audit.update(changed=True,method='direct guarded pass',updated=candidate)
            return checked(straight,mask,g,clear),audit
    answer=[wp[0]];replaced=[]
    for j,(a,b) in enumerate(zip(wp[:-1],wp[1:])):
        peak,risk=quality(index,a,b)
        if peak<.002 or j<protect or (active is not None and j not in active):
            answer.append(b);continue
        delta=b-a;length=np.linalg.norm(delta);span=np.abs(delta)
        # Orthogonal corners, and a family of diagonal approaches to a
        # seam. Enumerate endpoints in world coordinates, not grid stamps.
        options=[];best=None
        for f in (.65,.75,.85,.92,1.,1.08,1.16,1.30,1.5):
            k=0 if span[0]>span[1] else 1;l=1-k
            if span[l]<.055:continue
            offset=delta.copy();offset[k]=math.copysign(span[l]*f,delta[k])
            options.extend([[b-offset],[a+offset]])
        options.extend([[np.array([a[0],b[1]])],[np.array([b[0],a[1]])]])
        if length>.22:
            for side in [-1,1]:
                for r in [.06,.09,.12,.15,.18]:
                    k=0 if span[0]>span[1] else 1;l=1-k
                    if 2*r>span[k]-.05:continue
                    t=a.copy();t[l]+=r*side;t[k]+=math.copysign(r,delta[k])
                    u=b.copy();u[l]=t[l];u[k]-=math.copysign(abs(t[l]-b[l]),delta[k])
                    options.append([t,u])
        for mid in options:
            path=np.array([a,*mid,b]);segments=np.diff(path,axis=0)
            ds=np.linalg.norm(segments,axis=1)
            if np.any(ds<.055)or ds.sum()>1.28*length+.04:continue
            angles=segments/ds[:,None]
            if (np.sum(angles[1:]*angles[:-1],axis=1)<-.01).any():continue
            room=min(corner_clear(index,x)for x in mid)
            if room<.029:continue
            new=metrics(index,path)
            if new['max_risk']>=peak-.001 or new['sum_risk']>=risk:continue
            score=(round(new['max_risk'],4),round(new['sum_risk'],4),len(mid),-round(min(room,.044),4),float(ds.sum()))
            if best is not None and score>=best[0]:continue
            if not ok(path):continue
            best=score,mid,room
        if best:
            answer.extend(best[1]);replaced.append(dict(segment=j,corner_distance_m=best[2]))
        answer.append(b)
    if not replaced:return route,audit
    final=checked(answer,mask,g,clear)
    if not final or final['margin_m']+1.e-7<need:return route,audit
    improved=metrics(index,answer)
    if improved['sum_risk']>=prior['sum_risk']:return route,audit
    assert np.allclose(np.asarray(answer)[[0,-1]],wp[[0,-1]])
    audit.update(changed=True,method='guarded wheel seam bends',replaced=replaced,updated=improved)
    return final,audit


def tile_guard(mask,g,wp,yaw,rugs):
    # Protect any carpet edges near the old path. This is only a filter:
    # a carpet-blocked route is retained without edits for a separate policy.
    from scipy.spatial import cKDTree
    if not rugs:return mask
    safe=mask.copy()
    lo=wp.min(0)-.89;hi=wp.max(0)+.89
    for surface in rugs:
        xy=np.asarray(surface['xy'])
        if np.any(xy.max(0)<lo) or np.any(xy.min(0)>hi):continue
        h=min(.07,float(surface['z']))
        radius=math.sqrt(.07**2-(.07-h)**2+.020**2)+.028
        edge=np.concatenate([np.linspace(a,b,1+int(math.ceil(math.dist(a,b)/.008))) for a,b in zip(xy,np.roll(xy,1,axis=0))])
        tree=cKDTree((edge[None,:,:]-tile_wheel_offsets(yaw)[:,None,:]).reshape(-1,2))
        cells=np.argwhere(safe);points=g+.03*cells[:,::-1]
        dist=tree.query(points,k=1,distance_upper_bound=radius+.01)[0]
        safe[tuple(cells[dist<radius].T)]=False
    return safe

def tile_lattice(wp,g,mask,clear,need,index,turn_cost=.19):
    # Four undirected travel axes and one switching node per free cell.
    # Dijkstra trades length against steering changes and edge exposure.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    coords=np.rint((wp-g)/.03).astype(int)
    bot=np.maximum(coords.min(0)-15,0)
    top=np.minimum(coords.max(0)+16,np.asarray(mask.shape)[::-1])
    sel=np.s_[bot[1]:top[1],bot[0]:top[0]]
    free=mask[sel]&(clear[sel]+1.e-7>=need)
    loc=g+bot*.03
    shape=free.shape
    ids=np.full(shape,-1,'i4')
    n=int(free.sum())
    if not n or n>210000:return
    ids[free]=np.arange(n)
    points=loc+.03*np.argwhere(free)[:,::-1]
    start,end=ids[tuple((coords[[0,-1]]-bot).T[::-1])]
    if min(start,end)<0 or start==end:return
    # Distances to a seam in base coordinates, for parallel motion and
    # steering in place. A 36 mm guard includes tracking uncertainty.
    hazard=np.zeros((2,*shape),dtype='f4')
    for j,rows in enumerate(index):
        for x,l,h in rows:
            i=1-j
            if x<loc[j]-.04 or x>loc[j]+.03*shape[i]+.04:continue
            a=max(0,math.ceil((l-loc[i]-.039)/.03))
            b=min(shape[j],math.floor((h-loc[i]+.039)/.03)+1)
            if b<=a:continue
            y=(x-loc[j])/.03
            for idx in range(max(0,math.ceil(y-1.25)),min(shape[i],math.floor(y+1.25)+1)):
                r=min(1.,(.0375-abs(y-idx)*.03)/.009)
                view=hazard[0,a:b,idx]if j==0 else hazard[1,idx,a:b]
                np.maximum(view,r,out=view)
    hz=hazard[:,free];penalty=hz.max(0)
    rows=[];cols=[];weights=[]
    def link(a,b,w):
        rows.append(a);cols.append(b);weights.append(w)
    yy,xx=np.where(free)
    switches=np.arange(n)
    for k,(dx,dy) in enumerate(((1,0),(0,1),(1,1),(1,-1)),1):
        y=yy+dy;x=xx+dx
        valid=(y>=0)&(x>=0)&(x<shape[1])&(y<shape[0])
        a=np.flatnonzero(valid)
        a=a[free[y[a],x[a]]&free[yy[a],x[a]]&free[y[a],xx[a]]]
        b=ids[y[a],x[a]]
        r=np.maximum(hz[dx,a],hz[dx,b])if k<=2 else 0.
        # Clearance cost only breaks ties between similarly short options.
        dc=clear[sel][free]
        cost=.03*math.hypot(dx,dy)*(1.+13.*r+.14*np.clip((.15-np.minimum(dc[a],dc[b]))/.09,0.,1.))
        link(k*n+a,k*n+b,cost)
        link(switches,k*n+switches,.5*turn_cost+.20*penalty)
    graph=coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),shape=(n*5,n*5)).tocsr()
    dist,parent=dijkstra(graph,directed=False,indices=int(start),return_predecessors=True)
    if not np.isfinite(dist[end]):return
    path=[int(end)]
    node=int(end)
    while node!=start:
        node=int(parent[node])
        if node<0:return
        if node<n:path.append(node)
    path=points[path[::-1]]
    path[0]=wp[0];path[-1]=wp[-1]
    return path

def refine_route(route,mask,origin,yaw,edges,rugs=()):
    wp=np.asarray(route['waypoints']);g=np.asarray(origin)
    index=band_index(edges,yaw,wp);prior=metrics(index,wp)
    audit=dict(changed=False,prior=prior)
    if len(wp)<2 or prior['max_risk']<.002:return route,audit
    safe=tile_guard(mask,g,wp,yaw,rugs)
    clear=distance_transform_edt(mask)*.03
    old=checked(wp,mask,g,clear)
    need=min(.06,float(route.get('margin_m',.03)))
    if old:need=min(need,old['margin_m'])
    need=max(.0299,need)
    best=None
    def offer(points,kind):
        nonlocal best
        if points is None or len(points)<2:return
        arr=np.asarray(points)
        if not np.allclose(arr[[0,-1]],wp[[0,-1]],rtol=0.,atol=1e-9):return
        q=metrics(index,arr)
        if q['sum_risk']>=prior['sum_risk']-.001 or q['max_risk']>prior['max_risk']+1.e-6:return
        if q['length_m']>prior['length_m']*1.31+.055 or q['bends']>prior['bends']+8:return
        record=checked(arr,safe,g,clear)
        if not record or record['margin_m']+1.e-7<need:return
        turns=[float(corner_clear(index,p))for p in arr[1:-1]]
        q['corner_m']=min(turns,default=.10)
        tight=sum(max(0.,1.-d/.034)for d in turns)
        score=q['sum_risk']+q['max_risk']*.40+tight*.145+.055*q['bends']+.17*q['length_m']
        if best is None or score<best[0]:best=(score,kind,q,record)
    offer(wp[[0,-1]],'clear direct')
    if best is None or best[2]['max_risk']>.001:
        for turn_cost in (.185,.075):
            trial=tile_lattice(wp,g,safe,clear,need,index,turn_cost)
            offer(trial,'guarded heading lattice')
            if best and best[2]['max_risk']<.001 and best[2]['corner_m']>.034:break
        local,log=tile_local_bends(route,safe,g,yaw,edges)
        if log['changed']:offer(local['waypoints'],'guarded elbows')
    if best is None:return route,audit
    score,kind,metrics_after,record=best
    audit.update(changed=True,method=kind,updated=metrics_after)
    return record,audit

def refine_exit(plan,layerfile,after,back):
    if not back['found'] or 'tile_v2'not in plan:return back
    from bk_staged import masks,stamp
    assert after['accepted']
    opts=plan['tile_v2'];u=after['estimate']
    new=dict(back);log={}
    with np.load(layerfile)as z:
        g=z['origin']
        for key,name,posture in [('to_fold','opened','arms'),('exit','stowed','rest')]:
            if key not in opts['live']:continue
            gate=masks(u['yaw'],[z[posture]],1,0.)[0]
            mask=stamp(z[name],gate,g,u['xy'])
            yaw=plan['base_yaw_deg']
            if key=='exit':yaw=plan.get('exit_yaw_deg',yaw)
            new[key],log[key]=refine_route(back[key],mask,g,yaw,opts['live'][key],opts['rugs'])
    new['tile_refinement']=log
    return new

