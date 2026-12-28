"""Estimate upright chair pose from calibrated first-hit depth, with no actor labels.
Only an already-identified dining chair may be tracked. Filtering and fitting
use the previous visual prior. Evaluation of errors is a separate script.
"""
import json,math,os,sys
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from perception import single_frame,rotation
from functools import lru_cache
def angles(angle):return (angle+180.)%360.-180.
@lru_cache(None)
def surface(asset):
    assert asset=='chair_dining'
    with np.load(Path(os.environ['G2_MODEL_ROOT'])/'object_assets'/(asset+'.npz')) as a:
        tri=a['vertices'].astype(float)[a['faces']]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);w=np.linalg.norm(n,axis=1)
    w[(tri[:,:,2].max(1)<.45)|(w<1e-10)]=0
    rng=np.random.default_rng(612341)
    I=rng.choice(len(tri),85000,p=w/w.sum())
    weights=rng.dirichlet(np.ones(3),len(I))
    v=(tri[I]*weights[:,:,None]).sum(1)
    return cKDTree(v),v,n[I]/w[I,None]
def nearest(points,init,bank):
    tree,cloud,norm=bank
    state=np.array(init,float)
    for j in range(23):
        T=rotation(state[2])
        X=(points-[*state[:2],0.])@T
        d,index=tree.query(X)
        fit=d<max(.008,min(.08,float(np.quantile(d,.82))))
        if fit.sum()<80:return None
        u=norm[index[fit]]
        v=X[fit];y=cloud[index[fit]]
        err=np.einsum('ij,ij->i',v-y,u)
        # Current rotation derivative about the vertical world axis.
        J=np.c_[(u@T.T)[:,:2],v[:,0]*u[:,1]-v[:,1]*u[:,0]]
        scale=max(.002,1.4*np.median(abs(err)));h=1./np.sqrt(1.+(err/scale)**2)
        delta=np.linalg.lstsq(J*h[:,None],err*h,rcond=1e-5)[0]
        delta=np.clip(delta,[-.025,-.025,-.08],[.025,.025,.08])
        state+=delta*[1.,1.,180./np.pi]
        if np.max(np.abs(delta))<.00001:break
    x=(points-[*state[:2],0.])@rotation(state[2])
    d,ii=tree.query(x)
    cost=np.mean(np.minimum(d,.035))
    return dict(cost_m=float(cost),xy=state[:2].tolist(),yaw=float(state[2]%360),median_m=float(np.median(d)),inliers=float((d<=.012).mean()),iterations=j+1)
def crop(files,p,expected):
    clouds=[single_frame(path,i)[0] for i,path in enumerate(files)]
    xyz=np.concatenate(clouds)
    a=rotation(p['expected_yaw_deg'])
    relative=(xyz-[*expected,0.])@a
    # The catalog half-width is 285 mm. Keep 45 mm of lateral allowance;
    # a pure radial crop also admitted a neighboring vertical surface.
    ok=(relative[:,2]>.53)&(relative[:,2]<.85)&(abs(relative[:,0])<.330)&(relative[:,1]>-.430)&(relative[:,1]<.148)
    points=xyz[ok];_,ix=np.unique(np.rint(points/.005).astype(int),axis=0,return_index=True)
    return points[ix]
def fit(points,p,expected):
    a=float(p['expected_yaw_deg']);identity=p['asset'];b=rotation(a)
    axis=rotation(p['base_yaw_deg'])[:2,0]
    if len(points)<300:return dict(accepted=False,reason='insufficient_back_returns',count=len(points))
    cloud=surface(identity)
    rng=np.random.default_rng(3301870)
    train=points[rng.choice(len(points),min(1250,len(points)),replace=False)]
    group=[]
    for k in (-1.,0.,1.):
        for sign in (-1.,0.,1.):
            xy=np.asarray(expected)+k*.062*axis
            z=nearest(train,[*xy,a+sign*7.],cloud)
            if z and np.linalg.norm(np.subtract(z['xy'],expected))<=.165 and abs(angles(z['yaw']-a))<25.:group.append(z)
    group.sort(key=lambda v:v['cost_m'])
    if not group:return dict(accepted=False,reason='failed_association',count=len(points))
    best=nearest(points[::max(1,len(points)//4000)],[*group[0]['xy'],group[0]['yaw']],cloud)
    if best is None:return dict(accepted=False,reason='no_consensus',count=len(points))
    similar=[q for q in group if q['cost_m']<=group[0]['cost_m']+.001]
    maxjump=max(np.linalg.norm(np.subtract(f['xy'],best['xy'])) for f in similar)
    variation=max(abs(angles(f['yaw']-best['yaw'])) for f in similar)
    good=bool(best['inliers']>=.68 and best['median_m']<=.008 and maxjump<.020 and variation<5 and abs(angles(best['yaw']-a))<=12 and np.linalg.norm(np.subtract(expected,best['xy']))<.12)
    return dict(accepted=good,count=len(points),reason='coherent_back_surface' if good else 'ambiguous_pose_or_return_quality',estimate=best,initial_xy_m=list(map(float,expected)),initial_yaw_deg=a,stable_count=len(similar),trial_count=len(group),max_shift_m=float(maxjump),max_yaw_degrees=float(variation))
def estimate(folder,p,expected):
    files=sorted(folder.glob('v??.npz'))
    if not files:return dict(accepted=False,reason='missing_scan')
    return fit(crop(files,p,expected),p,expected)
def replan(p,layers,estimate,here):
    from refine_exit import viable,weight_route,kernel_union,stamp,FOUR,R,ndi
    if not estimate['accepted']:return dict(found=False,reason='not_localized')
    z=estimate['estimate'];a=p['asset']
    with np.load(layers) as h:
        origin=h['origin'];wide=h['wide_room'];fold=h['stand']
    cell=lambda xy:tuple(np.rint((np.asarray(xy)[:2]-origin)/R).astype(int)[::-1])
    s=cell(here);g=cell(p['goal']);o=cell(z['xy'])
    k=kernel_union(a,z['yaw'],fold)
    for pad in (3,2,1,0):
        guard=ndi.binary_dilation(k,structure=FOUR,iterations=pad) if pad else k
        grid=wide&~stamp(wide.shape,guard,o)
        if viable(grid,s,g):
            path,way,margin=weight_route(grid,s,g)
            return dict(found=True,additional_pad=pad,min_clearance_m=margin,path=(origin+path[:,::-1]*R).round(5).tolist(),waypoints=(origin+way[:,::-1]*R).round(5).tolist())
    return dict(found=False,reason='no_route_after_motion')
