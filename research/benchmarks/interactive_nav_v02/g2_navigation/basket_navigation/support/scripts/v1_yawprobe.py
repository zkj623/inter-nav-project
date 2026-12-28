"""Inspect ambiguous object orientations using measured multi-view ranges.

Re-render a candidate model only at rays in the observed local volume.
Each candidate has the same measured rays, including those that miss the
predicted mesh. Odd/even hashes keep fitting and validation pixels disjoint.
No map coordinate, parking marker, simulator actor ID or task label is used.
"""
from pathlib import Path
from functools import lru_cache
import os,sys,math
import numpy as np
from v1_release import R,ROOT,MODEL,read,sha,emit,table
import v1_depth_gain as gain
import v1_rig_solve as rig
def delta(a,b):return abs((a-b+180.)%360.-180.)
@lru_cache(12)
def shape(name):
    import open3d as o
    asset=MODEL/'object_assets'/(name+'.npz')
    with np.load(asset) as z:
        verts=np.ascontiguousarray(z['vertices'],dtype=np.float32);faces=np.ascontiguousarray(z['faces'],dtype=np.uint32)
    c=o.t.geometry.RaycastingScene(nthreads=1)
    c.add_triangles(o.core.Tensor(verts),o.core.Tensor(faces))
    return c,float(np.linalg.norm(verts[:,:2],axis=1).max()),verts[:,2].min(),verts[:,2].max(),sha(asset)
def pixels(cam,centre,r,low,high):
    dep=cam['depth_m'];eye=cam['eye'];K=cam['K'];A=cam['camera_to_world']
    d=(centre-eye)@A
    if d[2]<.18:return None
    h,w=dep.shape
    box=np.array([[x,y,z]for x in (-r,r) for y in (-r,r)for z in (low,high)])+centre
    p=(box-eye)@A
    uv=(p@K.T)[:,:2]/p[:,2:].clip(.1,None)
    a,b=np.maximum(0,np.floor(uv.min(0)-12)).astype(int)
    g,j=np.minimum([w,h],np.ceil(uv.max(0)+12)).astype(int)
    if g<=a or j<=b:return None
    y,x=np.mgrid[b:j,a:g];y=y.ravel();x=x.ravel()
    z=dep[y,x].astype(float)
    rays=np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(K).T@A.T
    rel=(eye-centre)+z[:,None]*rays
    keep=(z>.18)&(z<6.)&(rel[:,2]>low+.012)&(rel[:,2]<high+.015)&(np.sum(rel[:,:2]**2,axis=1)<(r+.009)**2)
    if keep.sum()<100:return None
    code=((x*73429+y*19391+x*y*3)%101)
    return eye-centre,rays[keep],z[keep],code[keep]
def compact(views,part,count):
    stack=[];groups=[]
    for j,(o,v,z,hashes) in enumerate(views):
        idx=np.flatnonzero((hashes<51) if not part else (hashes>=51))
        idx=idx[np.linspace(0,len(idx)-1,min(len(idx),count),dtype=int)]
        if not idx.size:raise ValueError('empty support')
        stack.append(np.c_[np.broadcast_to(o,(len(idx),3)),v[idx],z[idx]])
        groups.append(len(idx))
    pts=np.vstack(stack)
    return pts[:,:3],pts[:,3:6],pts[:,6],np.r_[0,np.cumsum(groups)[:-1]],np.array(groups)
def cast(mesh,pack,angle):
    import open3d as o
    origin,ray,z,ix,counts=pack
    theta=np.radians(angle);a=np.cos(theta);b=np.sin(theta);v=np.zeros_like(a);u=np.ones_like(a)
    B=np.stack([a,-b,v,b,a,v,v,v,u],axis=1).reshape(-1,3,3)
    scores=[]
    for i in range(0,len(B),24):
        M=B[i:i+24]
        request=np.concatenate((origin@M,ray@M),axis=-1)
        d=mesh.cast_rays(o.core.Tensor(request.astype('f4')),nthreads=1)['t_hit'].numpy()
        err=np.abs(d-z[None,:])
        loss=np.minimum(err,.025)*1000
        assert np.isfinite(loss).all()
        scores.append(np.add.reduceat(loss,ix,axis=1)/counts)
    return np.vstack(scores)
def unique(seq):
    out=[]
    for x in seq:
        if all(delta(x,y)>.02 for y in out):out.append(float(x%360.))
    return np.array(out)
def solve(q,cameras,validation_only=False):
    model=q['asset'];mesh,r,lo,hi,h=shape(model)
    ctr=np.asarray(q['sixd']['xyz_m'])
    angle=q['yaw'];hyp=[angle,*q['alternatives']]
    observed={}
    for name in q['views']:
        img=cameras[name];v=pixels(img,ctr,r,lo,hi)
        if v is not None:observed[name]=v
    info=dict(asset=model,expected_views=q['seen'],used_views=list(observed),baseline_deg=angle,baseline_alternatives=q['alternatives'],xyz_m=ctr,primary_deg=angle,hypotheses=hyp,changed=False,decision='insufficient_views',mesh_hash=h,physical_execution_authorized=False)
    views=list(observed.values())
    if len(views)<2:return info
    trial=compact(views,0,135);train=compact(views,0,540);test=compact(views,1,850)
    search=unique(hyp+[angle+t*6. for t in range(1,60)])
    start=cast(mesh,trial,search)
    seeds=list(hyp)
    for j in start.mean(1).argsort():
        if all(delta(search[j],x)>9 for x in seeds):seeds.append(search[j])
        if len(seeds)>=10:break
    fine=unique(hyp+[s+off for s in seeds for off in np.arange(-4.,4.01,.8)])
    guess=cast(mesh,train,fine)
    minima=[]
    for i in np.argsort(guess.mean(1)):
        if all(delta(x,fine[i])>6 for x in minima):minima.append(fine[i])
        if len(minima)>=10:break
    proposal=unique(hyp+[s+off for s in minima for off in np.arange(-.75,.751,.15)])
    vals=cast(mesh,train,proposal)
    ix=int(np.argmin(vals.mean(1)));winner=proposal[ix]
    rivals=[0]+([ix] if ix else [])
    for j in np.argsort(vals.mean(1)):
        if all(delta(proposal[j],proposal[i])>5. for i in rivals):rivals.append(int(j))
        if len(rivals)>=10:break
    label=proposal[rivals]
    test_scores=cast(mesh,test,label)
    pre=vals[rivals].mean(1);final=test_scores.mean(1)
    best=rivals.index(ix);before=final[0];after=final[best]
    improve=test_scores[0]-test_scores[best]
    materially_better=bool(after+max(.045,.025*before)<before and pre[best]+.04<pre[0])
    views_ok=bool((improve>.015).sum()>=2 and np.median(improve)>.0 and improve.min()>-.55)
    changed=bool(ix and materially_better and views_ok)
    selected=best if changed else 0
    retained=[selected]
    # Never collapse a close rival merely because the same view has more pixels.
    for j in np.argsort(pre+final):
        if all(delta(label[j],label[k])>5 for k in retained) and pre[j]<pre.min()+.28 and final[j]<final.min()+.28:
            retained.append(int(j))
    if not changed and best not in retained and delta(winner,angle)>5:retained.append(best)
    score=dict(used_views=list(observed),train=[int(z) for z in train[-1]],test=[int(z) for z in test[-1]],fit_deg=winner,primary_deg=label[selected],hypotheses=label[retained],changed=changed,decision='proposed' if changed else ('weak_gain' if not materially_better else 'views_disagree'),retained=retained,angle=label,train_mm=pre,test_mm=final,per_view_mm=test_scores,initial_test_mm=before,chosen_test_mm=final[selected],tested=len(search)+len(fine)+len(proposal))
    info.update(score)
    return info
def trial(base,sid,mode):
    p=base/sid/(mode+'.json')
    assert not p.exists()
    capture=R/('v1rgb'+sid+'a')/sid
    if mode=='clean':
        choice=R/('v1pick'+sid+'c');source=R/('v1plan'+sid+'c')
        assert sha(choice/'choice.json')==read(choice/'complete.json')['policy']
        tag=read(choice/'choice.json')['tag']
        f=source/'fusion'/(tag+'.json')
        assert sha(f)==read(source/'sealed.json')['predictions']['fusion/'+tag+'.json']
        calibrator=None
    else:
        source=R/('v1rc'+sid+'a')
        f=source/'predicted'/(mode+'.json')
        l=read(source/'sealed.json')
        assert l['predictions'][mode]==sha(f)
        fit=R/('v1rig'+sid+'a')
        assert l['study']==sha(fit/'sealed.json')
        adj=read(fit/'sealed.json')
        cm=fit/(mode+'.json')
        assert sha(cm)==adj['cases'][mode]
        calibrator=read(cm)
    scene=read(f);n=scene['frames']
    assert not scene['physical_execution_authorized'] and sid==scene['scene']
    results={};images={};locked={}
    seal=read(R/('v1gain'+sid+'a')/'sealed.json')
    assert seal['capture']==capture.parent.name
    for q in scene['measurements'].values():
        for name in q['views']:
            if name in images:continue
            i=int(name[1:]);assert i<n and name=='v%02d'%i
            pic=capture/(name+'.npz')
            assert sha(pic)==seal['inputs'][pic.name]
            if calibrator is None:
                with np.load(pic) as z:frame={k:z[k] for k in z}
            else:frame=rig.apply(gain.sample(capture,sid,i,mode),calibrator,i)
            images[name]=frame;locked[name]=sha(pic)
    for k,q in scene['measurements'].items():
        record=solve(q,images)
        record.update(confirmed=q['supported'],object_id=k)
        results[k]=record
    emit(p,dict(scene=sid,n=n,mode=mode,code=sha(Path(__file__)),source=str(f.relative_to(R)),input=sha(f),images=locked,records=results,physical_execution_authorized=False,scope='Observed depth reranking. Center held fixed at the estimated position. Axial range loss cap 25 mm. Train and validation pixels share the same views. Purely an orientation review, no automatic execution or path change.'))
    print('YAW',sid,mode,len(results),sum(int(z['changed'])for z in results.values()),[(k,q['decision'])for k,q in results.items() if q['decision']=='insufficient_views'],flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve()
    assert __debug__ and dest.parent==R and not dest.exists()
    for s in sys.argv[3:]:
        for mode in sys.argv[2].split(','):
            trial(dest,s,mode)
