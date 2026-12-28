"""Depth consistency test for an upright or slightly tilted CAD pose.
Use the measured foreground rays and the surrounding valid depth, including
pixels outside the candidate mask. Known background in front of the pose is
an occluder. A prediction in measured free space counts against the candidate.
No scene names, class priors, image labels or simulator poses in the rule.
"""
from pathlib import Path
import numpy as np
import open3d as o3d
from sixd import surface,refine

TOL=.020
def read_cam(file,stride=3):
    with np.load(file) as z:
        k=z['K'];Q=z['camera_to_world'];eye=z['eye'];d=z['depth_m']
    j=stride//2
    y,x=np.mgrid[j:d.shape[0]:stride,j:d.shape[1]:stride]
    keep=(d[y,x]>.18)&(d[y,x]<4.5)&np.isfinite(d[y,x])
    y,x=y[keep],x[keep]
    ray=(np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(k).T)@Q.T
    return eye,ray,d[y,x].astype(float)
def intersect(scene,M,eye,v):
    # Directions deliberately have camera z = 1, so t is optical-axis depth.
    R=M[:3,:3];p=M[:3,3]
    a=np.broadcast_to((eye-p)@R,v.shape)
    out=scene.cast_rays(o3d.core.Tensor(np.c_[a,v@R].astype('f4')),nthreads=1)
    return out['t_hit'].numpy()
def verify(cluster,model,transform,cams):
    scene=surface(model);M=np.asarray(transform)
    counts=dict(dense_views=0,occupied=0,free_conflict=0,occluded=0,observed=0,explained=0,views=0)
    for i,frame in cluster['frames'].items():
        for index in (0,1):
            eye,directions,depth=cams[i] if not index else cams['full'](i)
            h=intersect(scene,M,eye,directions)
            valid=np.isfinite(h)&(h>.18)
            occluded=valid&(depth<h-TOL)
            free=valid&(depth>h+TOL)
            ok=valid&~occluded&~free
            if (ok|free).sum()>=10:break
        counts['dense_views']+=index
        counts['occupied']+=int(ok.sum());counts['free_conflict']+=int(free.sum())
        counts['occluded']+=int(occluded.sum())
        counts['views']+=int((ok|free).sum()>=10)
        obs=frame['points']
        v=obs[np.linspace(0,len(obs)-1,min(len(obs),1200),dtype=int)]-eye
        distance=np.linalg.norm(v,axis=1)
        measured=intersect(scene,M,eye,v/distance[:,None])
        counts['observed']+=len(v)
        counts['explained']+=int((np.abs(measured-distance)<=TOL).sum())
    r=counts['free_conflict']/max(1,counts['occupied']+counts['free_conflict'])
    p=counts['explained']/max(1,counts['observed'])
    return dict(**counts,violation_fraction=r,coverage=p,consistent=bool(counts['views']>=2 and r<=.10 and p>=.70))
def test(cluster,model,cams):
    a=refine(cluster['points'],model['asset'],model)
    hypotheses=[a['primary'],*a['alternatives']]
    checks=[verify(cluster,model['asset'],q['T_world_object'],cams) for q in hypotheses]
    cost=lambda c:c['violation_fraction']+1.-c['coverage']
    k=min(range(len(checks)),key=lambda i:cost(checks[i]))
    return dict(**checks[k],hypotheses=len(checks),winner=k)
