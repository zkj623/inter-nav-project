"""Depth scale from overlaps of fixed RGB-D stations with measured poses.
Nothing from the template model, room metadata, map or task enters estimate().
Units are meters. World coordinates are right handed with Z up, axial depth.
"""
from pathlib import Path
import sys,os,math
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from v1_release import R,ROOT,read,sha,emit,table
CASES={'minus':.985,'same':1.,'plus':1.015}
def disturbed(source,seed,gain):
    rng=np.random.default_rng(seed)
    with np.load(source) as z:
        d=z['depth_m'].astype('f4')
        eye=z['eye']+rng.normal(0,.002,3)
        rot=Rotation.from_rotvec(rng.normal(0,math.radians(.08),3)).as_matrix()@z['camera_to_world']
        k=z['K'].astype(float)
    m=np.isfinite(d)&(d>.18)&(d<6.)
    noise=rng.normal(size=d.shape)*.003
    depth=np.full(d.shape,np.nan,dtype=np.float32)
    valid=m&(rng.random(d.shape)>.10)
    depth[valid]=d[valid]*gain+noise[valid]
    return dict(eye=eye,camera_to_world=rot,K=k,depth_m=depth)
def samples(z,stride):
    j=stride//2
    d=z['depth_m']
    y,x=np.mgrid[j:d.shape[0]:stride,j:d.shape[1]:stride]
    ok=np.isfinite(d[y,x])
    x,y=x[ok],y[ok]
    ray=np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(z['K']).T
    return ray*d[y,x,None]@z['camera_to_world'].T
def matches(src,target,delta,gain,radius):
    # src = source point minus its camera. delta = second eye minus first eye.
    d=target['depth_m'];k=target['K'];A=target['camera_to_world']
    p=(src*gain-delta)@A
    front=(p[:,2]>.24)&(p[:,2]<6.1)
    q=p[front]
    uv=(q@k.T)[:,:2]/q[:,2:]
    x,y=np.floor(uv).astype('i8').T
    w=3
    keep=(x>=w)&(y>=w)&(x<d.shape[1]-w)&(y<d.shape[0]-w)
    x=x[keep];y=y[keep]
    if len(x)<50:return None
    probe=np.c_[d[y,x],d[y,x-w],d[y,x+w],d[y-w,x],d[y+w,x]]
    good=np.isfinite(probe).all(axis=1)&(np.abs(probe[:,0]*gain-q[keep,2])<radius)&(np.ptp(probe,axis=1)<.12)
    if good.sum()<40:return None
    x=x[good];y=y[good];values=probe[good]
    r=np.c_[(x+.5-k[0,2])/k[0,0],(y+.5-k[1,2])/k[1,1],np.ones(len(y))]
    dr=(values[:,2]-values[:,1])[:,None]*r
    dr[:,0]+=(values[:,1]+values[:,2])*w/k[0,0]
    dt=(values[:,4]-values[:,3])[:,None]*r
    dt[:,1]+=(values[:,3]+values[:,4])*w/k[1,1]
    normal=np.cross(dr,dt)
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-8)
    # Weighted point-to-plane residual. Derivative includes both depth maps.
    x0=normal@(delta@A)
    slope=(normal*(src[front][keep][good]@A-r*values[:,:1])).sum(axis=1)
    valid=(np.abs(slope)>.35)&(np.abs((normal*r).sum(axis=1))>.42)&(np.abs(gain*slope-x0)<min(.082,radius))
    if valid.sum()<30:return None
    return x0[valid],slope[valid]
def tracks(images):
    # Restrict the fit by field of view alone. Reserve every fifth station as
    # source for validation and never use its images in the fitting pairs.
    parts=[samples(m,8) for m in images]
    edges=[]
    for i,z in enumerate(images):
        u=parts[i][::6]
        overlap=[]
        for j,b in enumerate(images):
            if j==i or j%5==0:continue
            delta=b['eye']-z['eye']
            if not .48<=np.linalg.norm(delta)<=7.:continue
            q=(u-delta)@b['camera_to_world']
            count=((q[:,2]>.25)&(q[:,2]<6.)&(np.abs(q[:,0])<.84*q[:,2])&(np.abs(q[:,1])<.52*q[:,2])).sum()
            if count>=25:overlap.append((-int(count),j,delta))
        for _,j,delta in sorted(overlap,key=lambda u:(u[0],u[1]))[:7]:
            edges.append((i,j,delta))
    return edges,parts
def pool(images,parts,edges,g,rad,holdout):
    rows=[]
    for i,j,delta in edges:
        if (i%5==0)!=holdout:continue
        t=matches(parts[i],images[j],delta,g,rad)
        if t is not None:rows.append((i,j,*t))
    return rows
def stats(rows):
    if not rows:return dict(edges=0,sources=0,points=0,multiplier=None,mad=None)
    by_source=defaultdict(list)
    for i,j,x,m in rows:
        by_source[i].append(float(np.median(x/m)))
    candidates=np.asarray([np.median(v) for v in by_source.values()])
    val=float(np.median(candidates))
    return dict(edges=len(rows),sources=len(by_source),points=sum(len(z[2]) for z in rows),multiplier=val,mad=float(np.median(np.abs(candidates-val))))
def estimate(images):
    edges,parts=tracks(images);g=1.;trace=[]
    for radius in (.10,.065,.045):
        v=stats(pool(images,parts,edges,g,radius,False));trace.append(v)
        if v['sources']<4:break
        g=float(np.clip(v['multiplier'],.977,1.023))
    tests=pool(images,parts,edges,1.,.10,True)
    hold=stats(tests)
    errors=[]
    for i,j,x,m in tests:
        errors.append((float(np.median(np.abs(m-x))),float(np.median(np.abs(g*m-x)))))
    pre,post=[float(a) for a in np.median(errors,axis=0)] if errors else (None,None)
    flags=[]
    if v['sources']<4 or v['edges']<7 or hold['edges']<2 or hold['sources']<2:flags.append('overlap')
    if v['mad'] is None or v['mad']>.008 or g in (.977,1.023):flags.append('scatter')
    if abs(g-1.)<.005:flags.append('small_change')
    if hold['multiplier'] is None or abs(hold['multiplier']-g)>.006:flags.append('holdout_disagrees')
    if pre is None or post>pre*.83:flags.append('insufficient_plane_improvement')
    return dict(chosen=g if not flags else 1.,candidate=g,fit=trace,validation=hold,original_residual_m=pre,changed_residual_m=post,flags=flags)
def sample(source,sid,k,case):
    return disturbed(source/('v%02d.npz'%k),408033+int(sid[1:])*100+k,CASES[case])
def trial(source,dest):
    sid=source.name
    assert dest.parent==source.parent.parent==R and not dest.exists() and read(source/'complete.json')['frames']==36
    p=source/'survey.json';assert sha(p)==read(R/'v1stations/sealed.json')[sid]
    locked={f.name:sha(f) for f in source.glob('v??.npz')};assert len(locked)==36
    dest.mkdir()
    results={};summary=[]
    for case in CASES:
        dataset=[sample(source,sid,j,case) for j in range(36)]
        q=estimate(dataset);results[case]=q
        emit(dest/(case+'.json'),q)
        print('FITTED',sid,case,round(q['chosen'],6),round(q['candidate'],6),q['fit'][-1]['sources'],q['validation']['sources'],q['flags'],flush=True)
    for case,fit in results.items():
        applied=CASES[case]
        summary.append(dict(scene=sid,case=case,frames=36,applied=applied,estimated=fit['candidate'],used=fit['chosen'],fit_sources=fit['fit'][-1]['sources'],held_sources=fit['validation']['sources'],pre_mm=None if fit['original_residual_m'] is None else fit['original_residual_m']*1000,post_mm=None if fit['changed_residual_m'] is None else fit['changed_residual_m']*1000,before_pct=100*abs(applied-1),after_pct=100*abs(applied*fit['chosen']-1),flags='|'.join(fit['flags'])))
    table(dest/'metrics.csv',summary)
    emit(dest/'sealed.json',dict(scene=sid,capture=source.parent.name,inputs=locked,procedure=sha(Path(__file__)),table=sha(dest/'metrics.csv'),outputs={k:sha(dest/(k+'.json')) for k in CASES},scope='Synthetic 10 percent independent missing depth, 3 mm Gaussian axial noise, 2 mm per-axis pose errors and 0.08 degrees per-axis rotation, with a common depth gain. Same noise masks for the three gains. Simulated camera extrinsics perturbed, no object labels used. Validation views used only to accept a proposal, not as independent test data.',physical_execution_authorized=False))
if __name__=='__main__':trial(*(Path(f).resolve() for f in sys.argv[1:3]))
