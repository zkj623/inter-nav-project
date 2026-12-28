"""RGB-D foreground fusion against a pre-existing static occupancy map.
No object identities/poses, benchmark task classes, or candidate subsets enter this module.
"""
import numpy as np
import cv2,os,json
from pathlib import Path
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from functools import lru_cache
cv2.setNumThreads(1)
def coarse_group(asset):
    return asset.split('_')[0]
def single_frame(packet,frame=0):
    with np.load(packet) as raw:
        z=raw['depth_m'].astype(float)
        intrinsics=raw['K'];rot=raw['camera_to_world'];eye=raw['eye']
    v,u=np.where(np.isfinite(z)&(z>.18)&(z<4.5))
    camera=np.c_[u+.5,v+.5,np.ones(len(u))]@np.linalg.inv(intrinsics).T*z[v,u,None]
    p=camera@rot.T+eye
    good=(p[:,2]>.045)&(p[:,2]<1.15)
    return p[good],np.c_[u[good],v[good],np.full(good.sum(),frame)]
def foreground(folder,grid,indices=None):
    """Backproject full frames and remove points near static walls and known furniture."""
    with np.load(grid) as raw:
        static=raw['blocked'];origin=raw['origin'];R=float(raw['resolution'])
    free=ndi.distance_transform_edt(~static)*R
    datasets=[]
    for i,f in enumerate(sorted(folder.glob('v[0-9][0-9].npz'))):
        if indices is not None and i not in indices:continue
        p,uv=single_frame(f,i)
        x,y=np.rint((p[:,:2]-origin)/R).astype(int).T
        ok=(x>=0)&(y>=0)&(x<free.shape[1])&(y<free.shape[0])
        ok[ok]=free[y[ok],x[ok]]>.05
        datasets.append(np.c_[p[ok],uv[ok],x[ok],y[ok]])
    table=np.concatenate(datasets)
    x,y=table[:,6:8].astype(int).T
    density=np.zeros(static.shape,np.int32);np.add.at(density,(y,x),1)
    groups,n=ndi.label(ndi.binary_dilation(density>=3,structure=np.ones((5,5))),np.ones((3,3)))
    clusters=[]
    labels=groups[y,x]
    for k in range(1,n+1):
        group=table[labels==k]
        if len(group)<100:continue
        xyz=group[:,:3]
        lo,hi=np.quantile(xyz,[.005,.995],axis=0)
        if hi[2]<.09 or hi[2]>1.06 or max(hi[:2]-lo[:2])>1.18: continue
        if min(hi[:2]-lo[:2])<.045:continue
        _,ix=np.unique(np.floor(xyz/.006).astype(int),axis=0,return_index=True)
        if len(ix)<90:continue
        cluster={'points':xyz[ix],'frames':{},'xyz_mid':((lo+hi)/2).tolist(),'bounds':(hi-lo).tolist(),'raw_n':len(group)}
        for no in sorted(set(group[:,5].astype(int))):
            g=group[group[:,5]==no];uv=g[:,3:5]
            if len(g)<70:continue
            box=np.quantile(uv,[.002,.998],axis=0).ravel()
            cluster['frames'][int(no)]={'box':box.tolist(),'points':g[:,:3],'n':len(g)}
        if cluster['frames']:clusters.append(cluster)
    return clusters

def envelope(points):
    # Horizontal center, vertical extent and horizontal long-side direction.
    lo,hi=np.quantile(points,[.001,.999],axis=0)
    inset=points[np.all((points>=lo-.003)&(points<=hi+.003),axis=1)]
    if len(inset)<12:inset=points
    pos,(lx,ly),theta=cv2.minAreaRect(np.ascontiguousarray(inset[:,:2],np.float32))
    return np.array(pos),np.array([max(lx,ly),min(lx,ly),hi[2]]),float((theta+(90 if lx<ly else 0))%180)
def rotation(deg):
    a=np.deg2rad(deg);c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
@lru_cache(maxsize=32)
def shape(path):
    with np.load(path) as z:
        vertices=z['vertices'];faces=z['faces']
    tris=vertices[faces]
    areas=np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1)
    rng=np.random.default_rng(623)
    faces=tris[rng.choice(len(areas),size=22000,p=areas/areas.sum())]
    r=rng.random((len(faces),2))
    r[r.sum(axis=1)>1]=1-r[r.sum(axis=1)>1]
    samples=faces[:,0]+(faces[:,1]-faces[:,0])*r[:,0,None]+(faces[:,2]-faces[:,0])*r[:,1,None]
    return samples,cKDTree(samples),np.ptp(vertices,axis=0)
def templates(library,catalog):
    names=json.loads(Path(catalog).read_text())['active_assets']
    return {a:shape(str(Path(library)/(a+'.npz'))) for a in names}
def summary(c):
    return dict(xyz=c['xyz_mid'],n=len(c['points']),dims=np.round(c['bounds'],3).tolist(),views={int(k):v['n'] for k,v in c['frames'].items()})
def near_sample(points,maxn):
    if len(points)<=maxn:return points
    return points[np.linspace(0,len(points)-1,maxn,dtype=int)]
def robust_cost(dist):
    return float(np.mean(np.minimum(dist,.04))+.01*np.mean(dist>.018))
def register(observed,shape,center,angle_seeds=36):
    """Gravity-aligned CAD fit. No artificial snapping to axis-aligned poses."""
    samples,tree,extent=shape
    initial=np.r_[center,np.clip(np.quantile(observed[:,2],.998)-extent[2],-.012,.05)]
    small=near_sample(observed,360)
    def score(a,pts,x):
        d,_=tree.query((pts-x)@rotation(a),distance_upper_bound=.05)
        return robust_cost(d)
    angles=np.arange(angle_seeds)*360./angle_seeds+3.7
    candidates=sorted([(score(a,small,initial),a) for a in angles])
    angles=[]
    for _,a in candidates:
        if not angles or min(abs((a-b+180)%360-180) for b in angles)>=27:angles.append(a)
        if len(angles)==4:break
    pts=near_sample(observed,1700)
    fits=[]
    for a in angles:
        x=initial.copy()
        for step in range(22):
            subset=small if step<8 else pts
            local=(subset-x)@rotation(a)
            dist,idx=tree.query(local)
            ok=dist<=max(.009,np.quantile(dist,.90))
            left=samples[idx[ok]];right=subset[ok]
            m1=left.mean(0);m2=right.mean(0)
            xx,xy=(left-m1)[:,:2].T;yx,yy=(right-m2)[:,:2].T
            a=float(np.degrees(np.arctan2(xx@yy-xy@yx,xx@yx+xy@yy)))
            x=m2-m1@rotation(a).T
            x[2]=np.clip(x[2],-.015,.05)
        fits.append((score(a,pts,x),a%360,x))
    fits.sort(key=lambda f:f[0])
    cost,a,x=fits[0]
    ambiguity=[float(v) for d,v,_ in fits if d<=cost+.0015]
    return {'fit_m':cost,'xyz':x.tolist(),'yaw':float(a),'other_yaws_deg':ambiguity[1:]}
def infer_cluster(cluster,bank,allow_groups=None):
    p=cluster['points'];pos,extent,angle=envelope(p)
    def delta(a):
        size=bank[a][2]
        target=np.array([max(size[:2]),min(size[:2]),size[2]])
        return float(np.linalg.norm(extent-target))
    ranks=sorted((delta(name),name) for name in bank if allow_groups is None or coarse_group(name) in allow_groups)
    trials=[]
    for shape_diff,a in ranks[:4]:
        fit=register(p,bank[a],pos)
        fit.update(asset=a,size_error_m=shape_diff,rank_score_m=fit['fit_m']+.055*shape_diff)
        trials.append(fit)
    trials.sort(key=lambda x:x['rank_score_m'])
    winner=trials[0]
    return {**winner,'group':coarse_group(winner['asset']),'xy':winner['xyz'][:2],
            'box_yaw':angle,'extent_m':extent.tolist(),'shape_only':ranks[0][1],
            'runner_up':trials[1]['asset'] if len(trials)>1 else None,
            'margin_m':trials[1]['rank_score_m']-winner['rank_score_m'] if len(trials)>1 else None,
            'views':len(cluster['frames']),'point_count':len(p)}
def first_view(cluster,bank):
    # One-view geometry reference. PCA over foreground points with their visible-surface mean.
    i=min(cluster['frames'])
    p=cluster['frames'][i]['points']
    mean=p.mean(0)
    _,extent,_=envelope(p)
    def err(asset):
        sz=bank[asset][2]
        return np.linalg.norm(extent-[max(sz[:2]),min(sz[:2]),sz[2]])
    name=min(bank,key=err)
    vec=np.linalg.eigh(np.cov(p[:,:2].T))[1][:,-1]
    yaw=float(np.degrees(np.arctan2(vec[1],vec[0]))%180)
    return dict(asset=name,group=coarse_group(name),xy=mean[:2].tolist(),yaw=yaw,box_yaw=yaw,frame=i)
def detect_scene(folder,grid,bank,ablations=False):
    result=[]
    for c in foreground(folder,grid):
        full=infer_cluster(c,bank)
        baseline=first_view(c,bank)
        view={'v%02d'%i:dict(box=v['box'],pixels=v['n']) for i,v in c['frames'].items()}
        valid=full['fit_m']<.012 and full['size_error_m']<.12 and full['views']>=2
        record=dict(multi=full,single=baseline,views=view,accepted=bool(valid))
        if ablations:
            # Match the same one-frame visible points; membership was obtained by the common multi-view foreground step.
            j=baseline['frame']
            first=c['frames'][j]
            record['single_fit']=infer_cluster({'points':first['points'],'frames':{j:first}},bank)
        result.append(record)
    return result
