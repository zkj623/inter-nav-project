"""Joint depth gain and relative six-dimensional camera pose corrections.

World-space registration on raw depth. Uses no inventory, CAD, extrinsic
ground truth, class, map, label, route, objective or task information.
The sensor estimates have finite Gaussian priors. An independent pixel
lattice checks whether to accept the complete update. Synthetic benchmark
truth is accessed only by v1_rig_grade.py, never by solve().
"""
from pathlib import Path
import os,sys,math
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from v1_release import R,ROOT,read,sha,emit,table
import v1_depth_gain as lab
def sample(z,stride,offset):
    K=z['K'];d=z['depth_m']
    y,x=np.mgrid[offset:d.shape[0]:stride,offset:d.shape[1]:stride]
    ok=np.isfinite(d[y,x]);y=y[ok];x=x[ok]
    return np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(K).T*d[y,x,None]
def pairs(raw,parts):
    # Select by visible overlap using only the rough poses. Keep up to
    # six neighboring views. Pair direction is meaningful in reprojection.
    edges=[]
    for i,z in enumerate(raw):
        src=parts[i][::5]@z['camera_to_world'].T
        order=[]
        for j,b in enumerate(raw):
            if i==j:continue
            delta=b['eye']-z['eye']
            if not .10<=np.linalg.norm(delta)<7.:continue
            q=(src-delta)@b['camera_to_world']
            ok=(q[:,2]>.25)&(q[:,2]<6.)&(np.abs(q[:,0])<.82*q[:,2])&(np.abs(q[:,1])<.49*q[:,2])
            if ok.sum()>=25:order.append((-int(ok.sum()),j))
        for _,j in sorted(order)[:6]:edges.append((i,j))
    return edges
def cost(rows):
    return float(np.median([np.median(np.abs(b)) for _,_,_,b in rows])) if rows else None
def linearize(source,target,P,Q,g,t,A,radius):
    # P and Q denote camera indices. Source vectors are raw axial-depth rays
    # in the current world orientation, with the camera origin subtracted.
    z=target['depth_m'];k=target['K']
    q=(source*g+t[P]-t[Q])@A[Q]
    valid=(q[:,2]>.22)&(q[:,2]<6.05)
    q=q[valid];src=source[valid]
    uv=(q@k.T)[:,:2]/q[:,2:]
    x,y=np.floor(uv).astype('i4').T
    w=4
    mask=(x>=w)&(y>=w)&(x<z.shape[1]-w)&(y<z.shape[0]-w)
    x,y,q,src=x[mask],y[mask],q[mask],src[mask]
    if len(q)<44:return None
    probe=np.c_[z[y,x],z[y,x-w],z[y,x+w],z[y-w,x],z[y+w,x]].astype('f8')
    ok=np.isfinite(probe).all(axis=1)&(np.abs(g*probe[:,0]-q[:,2])<2.*radius)&(np.ptp(probe,axis=1)<.14)
    if ok.sum()<32:return None
    l,r=probe[:,1],probe[:,2];u,d=probe[:,3],probe[:,4]
    ray=np.c_[(x+.5-k[0,2])/k[0,0],(y+.5-k[1,2])/k[1,1],np.ones(len(y))]
    v=(r-l)[:,None]*ray;v[:,0]+=(l+r)*w/k[0,0]
    wv=(d-u)[:,None]*ray;wv[:,1]+=(u+d)*w/k[1,1]
    normal=np.cross(v,wv)
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1.e-12)
    face=np.abs((ray*normal).sum(axis=1))
    # Bias-reduced target tangent offset from the 5-point stencil.
    depth=np.nan_to_num(probe.mean(1))
    target_world=ray@A[Q].T*depth[:,None]
    N=normal@A[Q].T
    dd=((src-target_world)*N).sum(1)
    residual=g*dd+N@(t[P]-t[Q])
    ok &= (face>.43)&(np.abs(residual)<radius)
    if ok.sum()<28:return None
    n=N[ok]
    J=np.c_[n,g*np.cross(src[ok],n),-n,-g*np.cross(target_world[ok],n),dd[ok]]
    return J,residual[ok]
def compute(data,parts,edges,g,t,A,radius):
    rays=[p@q.T for p,q in zip(parts,A)]
    rows=[]
    for i,j in edges:
        q=linearize(rays[i],data[j],i,j,g,t,A,radius)
        if q is not None:rows.append((i,j,*q))
    return rows
def solve(data,multiplier):
    n=len(data)
    assert 3<=n<=72 and .97<=multiplier<=1.03
    train=[sample(z,10,2) for z in data];test=[sample(z,10,7) for z in data]
    edges=pairs(data,train)
    t0=np.array([z['eye'] for z in data],float);A0=np.array([z['camera_to_world'] for z in data],float)
    t=t0.copy();A=A0.copy();g=multiplier
    # Point-to-plane offsets are correlated within a view. Cap effective
    # weight at 120 returns per pair. Do not pin an arbitrary noisy camera.
    sigma=np.tile([.002,.002,.002,math.radians(.08),math.radians(.08),math.radians(.08)],n)
    P=(.004/np.r_[sigma,.002])**2
    initial=compute(data,test,edges,g,t,A,.027)
    trace=[];errors=[];support=[0]*n
    for radius in (.037,.026,.021,.018,.016):
        rows=compute(data,train,edges,g,t,A,radius)
        h=np.diag(P)
        dx=np.c_[t-t0,Rotation.from_matrix(A@A0.transpose(0,2,1)).as_rotvec()].ravel()
        b=-P*np.r_[dx,g-multiplier]
        support=[0]*n
        for i,j,J,e in rows:
            scale=1./(1.+(e/.006)**2)
            weights=min(1.,120./len(e))*scale
            ids=np.r_[6*i:6*i+6,6*j:6*j+6,6*n]
            h[np.ix_(ids,ids)]+=J.T@(weights[:,None]*J)
            b[ids]-=J.T@(e*weights)
            support[i]+=1;support[j]+=1
        d=np.linalg.solve(h,b)
        step=d[:-1].reshape(n,6)
        t+=step[:,:3]
        A=Rotation.from_rotvec(step[:,3:]).as_matrix()@A
        g+=d[-1]
        trace.append(dict(links=len(rows),sources=sum(s>0 for s in support),points=sum(len(e) for _,_,_,e in rows),depth_multiplier=float(g),median_m=cost(rows),max_step_m=float(np.linalg.norm(step[:,:3],axis=1).max())))
    after=compute(data,test,edges,g,t,A,.027)
    baseline={(i,j):(len(e),float(np.median(np.abs(e)))) for i,j,_,e in initial}
    current={(i,j):(len(e),float(np.median(np.abs(e)))) for i,j,_,e in after}
    shared=sorted(set(baseline)&set(current));npre=sum(z[0] for z in baseline.values());npost=sum(z[0] for z in current.values())
    diffs=[[baseline[k][1],current[k][1]] for k in shared];a=b=None;fraction=0.
    if diffs:
        a,b=map(float,np.median(diffs,axis=0))
        fraction=float(np.mean([y<x for x,y in diffs]))
    if len(shared)<max(8,.85*len(baseline)) or npost<.96*npre:errors.append('insufficient_overlap')
    if a is None or b>.91*a or fraction<.60:errors.append('insufficient_validation_improvement')
    moves=np.linalg.norm(t-t0,axis=1)
    angles=np.degrees(Rotation.from_matrix(A@A0.transpose(0,2,1)).magnitude())
    if moves.max()>.011 or angles.max()>.42:errors.append('pose_jump')
    if abs(g-multiplier)>.0025 or not .977<g<1.023:errors.append('gain_jump')
    if not np.isfinite(np.r_[t.ravel(),A.ravel(),g]).all():raise ValueError('nonfinite update')
    accept=not errors
    return dict(accepted=accept,flags=errors,initial_gain=multiplier,proposed_gain=float(g),gain=float(g) if accept else multiplier,history=trace,common_links=len(shared),pre_points=npre,post_points=npost,win_fraction=fraction,before_m=a,after_m=b,views=[dict(eye=v.tolist(),rotation=r.tolist(),support=s,move_m=float(m),turn_deg=float(ang)) for v,r,s,m,ang in zip(t if accept else t0,A if accept else A0,support,moves,angles)])
def apply(raw,correction,i):
    r=correction['views'][i]
    return dict(eye=np.asarray(r['eye']),camera_to_world=np.asarray(r['rotation']),K=raw['K'],depth_m=raw['depth_m']*correction['gain'])
def trial(source,dest):
    assert __debug__ and source.parent==dest.parent==R and not dest.exists()
    lock=read(source/'sealed.json');sid=lock['scene'];img=R/lock['capture']/sid
    assert not lock.get('physical_execution_authorized',False) and lock['procedure']==sha(Path(lab.__file__))
    assert all(sha(img/k)==v for k,v in lock['inputs'].items())
    dest.mkdir();hashed={};rows=[]
    for case in ['minus','plus','same']:
        f=source/(case+'.json')
        assert lock['outputs'][case]==sha(f)
        batch=[lab.sample(img,sid,i,case) for i in range(36)]
        report=solve(batch,read(f)['chosen'])
        p=dest/f.name;emit(p,report);hashed[case]=sha(p)
        x=dict(scene=sid,case=case,accepted=int(report['accepted']),common=report['common_links'],win=report['win_fraction'],pre_mm=1000*(report['before_m'] or 0),post_mm=1000*(report['after_m'] or 0),delta=report['gain']-report['initial_gain'],flags='|'.join(report['flags']))
        rows.append(x)
        print('RIG',sid,case,x['accepted'],x['common'],round(x['pre_mm'],3),round(x['post_mm'],3),round(x['delta'],6),x['flags'],flush=True)
    table(dest/'validation.csv',rows)
    emit(dest/'sealed.json',dict(scene=sid,source=sha(source/'sealed.json'),code=sha(Path(__file__)),cases=hashed,physical_execution_authorized=False,scope='Relative RGB-D registration. Input poses are perturbed measurements. Separate source-pixel sets for fit and validation within the same images. Calibration support only. No external pose guarantee.'))
if __name__=='__main__':trial(*(Path(x).resolve() for x in sys.argv[1:3]))
