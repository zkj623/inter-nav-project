"""Choose a drop with a feasible, clearance-weighted exit for the actual stowed G2.
Pure planner. All dynamic locations come from the RGB-D estimates. No episode
annotations. Fixed base yaw throughout carrying and holonomic exit.
"""
import sys,json,os,math
from pathlib import Path
import numpy as np,cv2
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from planner import Scene,Instance,kernels,stamp,R,FOUR
from staging import Staging,LIB,view,dilated,obstacle
from perception import rotation
from pose_eval import write_csv
def weight_route(mask,s,t):
    clear=ndi.distance_transform_edt(mask)*R
    costs=1+9*np.exp(-clear/.05)
    cells=np.argwhere(mask)
    ix=np.full(mask.shape,-1,dtype=int);ix[mask]=np.arange(len(cells))
    a=[];b=[];w=[]
    for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
        y,x=cells.T
        keep=(0<=x+dx)&(x+dx<mask.shape[1])&(y+dy<mask.shape[0])
        j=np.flatnonzero(keep);r,c=y[j],x[j]
        good=mask[r+dy,c+dx]&mask[r,c+dx]&mask[r+dy,c]
        j=j[good];r,c=y[j],x[j]
        a.append(j);b.append(ix[r+dy,c+dx])
        w.append((costs[r,c]+costs[r+dy,c+dx])*.5*R*np.hypot(dx,dy))
    graph=coo_matrix((np.concatenate(w),(np.concatenate(a),np.concatenate(b))),shape=(len(cells),len(cells))).tocsr()
    assert mask[s] and mask[t]
    dist,pred=dijkstra(graph,directed=False,indices=ix[s],return_predecessors=True)
    assert np.isfinite(dist[ix[t]])
    path=[ix[t]]
    while path[-1]!=ix[s]:path.append(pred[path[-1]])
    route=cells[path[::-1]]
    # Shortcut only if the supercover is clear and the minimum margin is preserved.
    way=[route[0]]
    k=0
    while k<len(route)-1:
        for end in range(min(k+42,len(route)-1),k,-1):
            box=route[k:end+1]
            threshold=min(.12,float(clear[tuple(box.T)].min()))
            line=np.linspace(route[k],route[end],150)
            y,x=line.T
            ys=[np.floor(y).astype(int),np.ceil(y).astype(int)]
            xs=[np.floor(x).astype(int),np.ceil(x).astype(int)]
            if any(clear[yy,xx].min()<threshold-.000001 for yy in ys for xx in xs):continue
            break
        k=end;way.append(route[k])
    return route,np.array(way),float(clear[tuple(route.T)].min())
def viable(mask,s,t):
    if not(mask[s] and mask[t]):return False
    img=mask.astype('u1')
    cv2.floodFill(img,None,(int(s[1]),int(s[0])),2,flags=4)
    return bool(img[t]==2)
def to_scene(priors,observed,sid):
    obs=json.loads((observed/(sid+'.json')).read_text())['objects']
    with np.load(priors/(sid+'.npz')) as m:static={k:m[k] for k in m}
    scene=Scene(static,[Instance(o['key'],o['asset'],o['xy'],o['yaw'],o['park']) for o in obs],LIB)
    return scene,Staging(scene,static),static['floor'].astype(bool)
def kernel_union(a,theta,stand):
    # G2-height layers and the nominal projection are both required.
    def centerpad(x,n):
        h=(n-x.shape[-1])//2
        return np.pad(x,((0,0),(h,h),(h,h)) if x.ndim==3 else ((h,h),(h,h)))
    sz=151
    kernels_yaw=[];mesh=[]
    for bias in [-3.,0.,3.]:
        k=kernels(str(LIB/(a+'.npz')),round(theta+bias,3))
        ks=centerpad(k['nominal'],sz)
        kernels_yaw.append(ks);mesh.append(centerpad(obstacle(a,round(theta+bias,3)),sz))
    dyn=np.maximum.reduce(mesh)
    partial=np.maximum.reduce(kernels_yaw).astype(bool)
    for v,q in zip(dyn,stand):
        if not q.any():continue
        partial |= fftconvolve(v.astype('f4'),q[::-1,::-1].astype('f4'),mode='same')>.5
    return partial
def near_floor(folder,scene,yaw):
    # Screen the 4..120 mm height interval omitted from the benchmark's wall map.
    # Points on active objects are handled separately. Unknown cells are logged.
    hits=np.zeros(scene.base['blocked'].shape,'i4')
    total=np.zeros_like(hits)
    for f in sorted(folder.glob('v??.npz')):
        with np.load(f) as p:
            d=p['depth_m']
            v,u=np.where(np.isfinite(d)&(d<5.)&(d>.2))
            xyz=(np.c_[u+.5,v+.5,np.ones(len(u))]@np.linalg.inv(p['K']).T*d[v,u,None])@p['camera_to_world'].T+p['eye']
        valid=(xyz[:,2]>-.015)&(xyz[:,2]<.12)
        xyz=xyz[valid];cells=np.rint((xyz[:,:2]-scene.origin)/R).astype(int)
        ok=(cells>=0).all(1)&(cells[:,0]<hits.shape[1])&(cells[:,1]<hits.shape[0])
        yx=tuple(cells[ok,::-1].T)
        np.add.at(total,yx,1)
        np.add.at(hits,yx,(xyz[ok,2]>.004).astype(int))
    low=(hits>=3)&(hits>=total*.25)
    for k,m in enumerate(scene.masks):low &= ~m[0]['fit']
    low=ndi.binary_closing(low,structure=np.ones((3,3)))
    tags,n=ndi.label(low,structure=np.ones((3,3)))
    sizes=np.bincount(tags.ravel());sizes[0]=0
    low=sizes[tags]>=5
    # Wheel-center coordinates agree with the G2 steering model.
    oy,ox=np.mgrid[-20:21,-20:21]*R
    foot=np.zeros_like(ox,dtype=bool)
    for x,y in [(.23,.218),(.23,-.218),(-.23,.218),(-.23,-.218)]:
        u,v=rotation(yaw)[:2,:2]@np.array([x,y])
        foot |= (ox-u)**2+(oy-v)**2<=.092**2
    unsafe=cv2.dilate(low.astype('u1'),foot.astype('u1'))>0
    return total>=3,low,unsafe
def search(priors,observed,candidate,dest,images=None):
    c=json.loads(candidate.read_text());sid=c['task'][:3]
    scene,body,floor=to_scene(priors,observed,sid)
    i=next(i for i,o in enumerate(scene.items) if o.key==c['instance'])
    o=scene.items[i];a=o.asset
    s=scene.cell(c['start']);t=scene.cell(c['goal'])
    yaw=c['pick']['base_yaw_deg']
    base=np.array(c['pick']['pick_xy']);p=scene.cell(base)
    occ,clear=body.context([],i)
    stand=view(a,yaw,'standby')
    observed_floor=np.zeros_like(clear);lip=observed_floor.copy();wheel=lip.copy()
    if images:
        observed_floor,lip,wheel=near_floor(images/sid,scene,yaw)
        clear &= ~wheel
        print('floor samples',int(observed_floor.sum()),int(lip.sum()),'low features. Wheel blocked at old drop:',bool(wheel[scene.cell(c['alternative']['drop_base_xy_m'])]),flush=True)
    free=clear&~dilated(occ,stand);swept=free&~dilated(occ,view(a,yaw,'swept'))
    carried=clear&~dilated(occ,view(a,yaw,'hold'))
    labels=ndi.label(carried,FOUR)[0]
    admissible=swept&(labels==labels[p])
    assert labels[p] and admissible[p]
    ks=kernel_union(a,o.yaw,stand)
    fit=kernels(str(LIB/(a+'.npz')),round(o.yaw,3))['fit']
    forbidden=scene.base['blocked']|~floor|lip
    for j in range(len(scene.items)):
        if i!=j:forbidden |= scene.masks[j][0]['fit']
    n=fit.shape[0]//2
    bad=fftconvolve(np.pad(forbidden.astype('f4'),n,constant_values=1),fit[::-1,::-1].astype('f4'),mode='valid')>.5
    dist=ndi.distance_transform_edt(admissible)*R
    d_hold=ndi.distance_transform_edt(carried)*R
    opts=np.argwhere(admissible)
    by=(opts-p)*R
    length=np.linalg.norm(by,axis=1)
    valid=(length>=.2)&(length<3.0)
    rows=[];winner=None;counts=dict(room=int(valid.sum()),fits=0,carry=0,exits=0,connected=0)
    for j in np.argsort(length[valid]):
        q=tuple(opts[valid][j]);offset=scene.world(q)-scene.world(p)
        xy=np.array(o.xy)+offset;cell=scene.cell(xy)
        if bad[cell]:continue
        counts['fits']+=1
        line=np.rint(np.linspace(p,q,120)).astype(int)
        margin=d_hold[tuple(line.T)].min()
        if margin<.025:continue
        counts['carry']+=1
        for pad in [3,2,1,0]:
            guard=ndi.binary_dilation(ks,structure=FOUR,iterations=pad) if pad else ks
            after=free&~stamp(free.shape,guard,cell)
            if not viable(after,q,t):continue
            counts['exits']+=1
            # Original start must also be reconnected in the nominal map.
            check=clear&~stamp(free.shape,guard,cell)
            if not viable(check,s,t):continue
            counts['connected']+=1
            min_margin=R
            d=np.linalg.norm(offset)
            score=float(d+2.*max(0.,.10-margin)+2.*max(0.,.10-dist[q])-pad*.25-min(min_margin,.1))
            r=dict(dx=float(offset[0]),dy=float(offset[1]),transfer_m=float(d),pad_cells=pad,straight_carry_margin_m=float(margin),release_margin_m=float(dist[q]),exit_margin_m=min_margin,score=score)
            rows.append(r)
            if winner is None or score<winner[0]:winner=score,r,xy,q,offset,after
            break
    dest.mkdir(parents=True,exist_ok=False)
    print(counts)
    write_csv(dest/'solutions.csv',rows)
    print(c['task'],len(rows),'fixed-yaw solutions',flush=True)
    if not winner:
        (dest/'status.json').write_text(json.dumps(dict(ok=False,reason='No robust candidate')))
        return
    _,r,xy,q,offset,after=winner
    route,way,min_margin=weight_route(after,q,t)
    r['exit_margin_m']=min_margin
    print(r,flush=True)
    print('way',scene.world(way).round(3).tolist())
    current=c['alternative']
    c['pre_refinement']=dict(drop_xy_m=current['drop_object_xy_m'],hold_margin=current['clear_25mm_hold'],exit_margin=current['clear_25mm_depart'])
    c['alternative']={**r,'found':True,'drop_object_xy_m':xy.tolist(),'drop_base_xy_m':(base+offset).tolist(),'direct_transfer_m':float(np.linalg.norm(offset)),'approach_xy_m':current['approach_xy_m'],'carry_xy_m':np.linspace(base,base+offset,18).tolist(),'after_xy_m':scene.world(route).round(5).tolist(),'waypoints_after':scene.world(way).round(5).tolist(),'assumptions':'Fixed yaw. Released object yaw hypotheses -3/0/+3° plus stated XY padding. Full standby envelopes and base mask checked.'}
    np.savez_compressed(dest/'layers.npz',admissible=admissible,post_free=after,held_free=carried,origin=scene.origin,wide_room=free,observed_floor=observed_floor,near_floor=lip,unsafe_wheel=wheel)
    (dest/'plan.json').write_text(json.dumps(c,indent=2))
if __name__=='__main__':search(*map(Path,sys.argv[1:]))
