"""Re-identify an already tracked upright basket from calibrated depth only.
No simulator actor or task marker is available to this module.
"""
from pathlib import Path
from functools import lru_cache
import os,math,sys
import numpy as np
from scipy.spatial import cKDTree
from perception import single_frame,templates,infer_cluster,rotation,near_sample
from chair_track import nearest,angles
@lru_cache(1)
def surface(name):
    assert name=='basket_woven'
    with np.load(Path(os.environ['G2_MODEL_ROOT'])/'object_assets'/(name+'.npz'))as f:
        vertices=f['vertices'].astype(float);tri=vertices[f['faces']]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);sizes=np.linalg.norm(n,axis=1)
    sizes[sizes<1.e-9]=0
    rng=np.random.default_rng(129111)
    ids=rng.choice(len(tri),100000,p=sizes/sizes.sum())
    cloud=(tri[ids]*rng.dirichlet([1.,1.,1.],len(ids))[:,:,None]).sum(1)
    return (cKDTree(cloud),cloud,n[ids]/sizes[ids,None]),np.maximum(abs(vertices.min(0)),abs(vertices.max(0)))
def axis(d):return abs((d+90.)%180.-90.)
def _dense_consensus(points,surf,seeds,partial,anchor):
    """Polish every surviving coarse solution, retaining independent pitch witnesses.

    A fixed 23-step sparse ICP fit can run out of iterations before reaching a
    stationary point. Test convergence against both views at the original 4 mm
    voxel resolution. Do not cherry-pick seeds, relax gates, or force an angle.
    """
    if not seeds or len(partial)!=2:
        return None
    # The two independent view winners must already agree with the initial
    # joint solution. Joint fitting cannot rescue incompatible observations.
    if any(math.dist(x['xy'],anchor['xy'])>=.015 or
           axis(x['yaw']-anchor['yaw'])>=5. for x in partial):
        return None
    def loss(state):
        d=surf[0].query((points-[*state['xy'],0.])@rotation(state['yaw']))[0]
        return float(np.minimum(d,.035).mean())
    refined=[]
    for seed in [anchor,*seeds]:
        x=seed
        for _ in range(2):
            x=nearest(points,[*x['xy'],x['yaw']],surf)
            if not x:return None
            if x['iterations']<23:break
        if not (x['inliers']>=.68 and x['median_m']<=.008 and x['cost_m']<.012):
            return None
        if x['cost_m']>loss(seed)+.0001:
            return None
        refined.append(x)
    return refined[0],refined[1:]

def estimate(files,xy_prior,asset,yaw,profile='verify'):
    assert profile in ('verify','released') and asset=='basket_woven'
    surf,extent=surface(asset);prior=np.array(xy_prior,dtype=float)
    if len(files)!=2 or len(set(map(str,files)))!=2:return dict(status='need_two_views',accepted=False)
    assert prior.shape==(2,) and np.isfinite(prior).all()
    rot=rotation(yaw);groups={};all_pts=[];record=[];centers=[]
    for j,path in enumerate(files):
        xyz,_=single_frame(path,j)
        local=(xyz-[*prior,0.])@rot
        keep=(local[:,2]<extent[2]+.022)&(abs(local[:,0])<extent[0]+.045)&(abs(local[:,1])<extent[1]+.045)
        # Near/far surfaces outside this axis-aligned test in the tracked
        # object frame cannot determine the basket's current orientation.
        p=xyz[keep]
        if len(p)<500:return dict(status='insufficient_returns',accepted=False,count=len(p))
        span=np.quantile(local[keep],.98,axis=0)-np.quantile(local[keep],.02,axis=0)
        if span[2]<.19 or min(span[:2])<.23 or np.quantile(p[:,2],.995)<.34:
            return dict(status='partial_view',accepted=False)
        groups[j]=dict(points=p,n=len(p));all_pts.append(p);centers.append(np.median(p,axis=0))
        record.append(dict(retained=len(p),discarded=len(xyz)-len(p),span_m=span.tolist()))
    whole=np.concatenate(all_pts)
    _,ind=np.unique(np.rint(whole/.004).astype('i4'),axis=0,return_index=True);points=whole[ind]
    bank=templates(Path(os.environ['G2_MODEL_ROOT'])/'object_assets',Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    guess=infer_cluster(dict(points=points,frames=groups),bank)
    basic=dict(source='calibrated virtual depth head and pre-existing track',method='basket-local-v2',xy_prior_m=prior.tolist(),yaw_prior_deg=float(yaw),profiles=record,unconstrained=guess,accepted=False)
    if guess['asset']!=asset or guess['fit_m']>=.012:
        return dict(**basic,status='class_or_shape_disagreement')
    cap=.035 if profile=='verify'else .07
    # Independently estimate from the two pitches. Do not carry one view's
    # solution to another. Quantify fit against the complementary returns.
    starts=[[*(prior+fraction*(np.array(guess['xy'])-prior)),yaw+offset]for fraction in (0.,1.)for offset in (-8.,0.,8.)]
    trials=[];partial=[]
    for j,p in enumerate(all_pts):
        q=near_sample(p,1500)
        proposals=[nearest(q,s,surf)for s in starts]
        proposals=[x for x in proposals if x and math.dist(x['xy'],prior)<cap+.015 and axis(x['yaw']-yaw)<22.]
        if not proposals:return dict(**basic,status='lost_track')
        best=min(proposals,key=lambda x:x['cost_m'])
        test=all_pts[1-j]
        residual=surf[0].query((test-[*best['xy'],0.])@rotation(best['yaw']))[0]
        score=float(np.mean(residual<=.012))
        partial.append(dict(**best,novel_pitch_fraction=score,novel_pitch_median_mm=float(np.median(residual))*1000.))
        trials.extend([x for x in proposals if x['cost_m']<=best['cost_m']+.001])
    basic.update(view_fits=partial)
    pt=min(trials,key=lambda m:m['cost_m'])
    best=nearest(near_sample(points,3800),[*pt['xy'],pt['yaw']],surf)
    if not best:return dict(**basic,status='no_joint_solution')
    sparse_spread=max(math.dist(x['xy'],best['xy'])for x in trials+partial)
    sparse_angle=max(axis(x['yaw']-best['yaw'])for x in trials+partial)
    if sparse_spread>=.015 or sparse_angle>=5.:
        refined=_dense_consensus(points,surf,trials,partial,best)
        basic['dense_review']=dict(raw_spread_mm=sparse_spread*1000.,
            raw_angle_spread_deg=sparse_angle,seed_count=len(trials),
            points=len(points),completed=refined is not None)
        if refined is not None:
            best,trials=refined
            basic['method']='basket-local-v2+dense-consensus'
    theta=axis(best['yaw']-yaw);delta=math.dist(best['xy'],prior)
    spread=max(math.dist(x['xy'],best['xy'])for x in trials+partial)
    variation=max(axis(x['yaw']-best['yaw'])for x in trials+partial)
    solution=dict(**best,asset=asset,fit_m=best['cost_m'],point_count=len(points),views=2,other_yaws_deg=[(best['yaw']+180.)%360.])
    # Independent broad fit to all permitted classes and angles. A square
    # outline can converge at a quarter turn while the handles are wrong.
    checks=dict(axis_correspondence=bool(axis(guess['yaw']-best['yaw'])<=12.),inside_gate=bool(delta<cap and theta<=(5. if profile=='verify'else 12.)),single_pose=bool(spread<.015 and variation<5.),surface=bool(best['inliers']>=.68 and best['median_m']<=.008 and best['cost_m']<.012),two_views=all(x['novel_pitch_fraction']>=.65 and x['novel_pitch_median_mm']<=8. for x in partial))
    accepted=all(checks.values())
    basic.update(checks=checks,estimate=solution,accepted=accepted,status='consistent' if accepted else 'reobserve',xy_residual_m=delta,min_heading_error_deg=theta,spread_mm=1000*spread,angle_spread_deg=variation)
    return basic
