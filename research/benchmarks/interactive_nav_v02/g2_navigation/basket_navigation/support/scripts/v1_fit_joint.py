"""Refine observed upright poses without adding cameras or looking up task labels.
For unresolved objects only, jointly estimate a small center correction and yaw.
The train pixels provide the rigid fit. A second set of pixels in the same views
tests a bounded update. Preserve close rotation hypotheses for contact review.
"""
from pathlib import Path
import sys,os,math
import numpy as np
import open3d as o
from v1_release import ROOT,R,MODEL,sha,read,emit,table
from v1_yawprobe import delta,shape,pixels,compact,unique,gain,rig
def matrix(a):
    t=np.radians(a);c=np.cos(t);s=np.sin(t);u=np.ones_like(c);v=np.zeros_like(c)
    return np.stack([c,-s,v,s,c,v,v,v,u],axis=-1).reshape(-1,3,3)
def refine(mesh,packet,seeds):
    origin,ray,z,ix,num=packet
    pts=origin+ray*z[:,None]
    n=len(seeds);h=len(pts)
    r=np.radians(np.array(seeds,dtype='f8'))
    centers=np.zeros((n,3))
    view_weights=1./np.repeat(num,num)
    for it in range(9):
        B=matrix(np.degrees(r))
        v=(pts[None]-centers[:,None])@B
        out=mesh.compute_closest_points(o.core.Tensor(np.ascontiguousarray(v.reshape(-1,3).astype('f'))),nthreads=1)
        closest=out['points'].numpy().reshape(n,h,3)
        normal=out['primitive_normals'].numpy().reshape(n,h,3)@B.transpose(0,2,1)
        resid=v-closest;dist=np.linalg.norm(resid,axis=2)
        b=((resid@B.transpose(0,2,1))*normal).sum(-1)
        offset=pts[None]-centers[:,None]
        derivative=normal[:,:,1]*offset[:,:,0]-normal[:,:,0]*offset[:,:,1]
        A=np.concatenate([normal,derivative[:,:,None]],axis=2)
        loss=.006 if it<3 else .003
        good=(dist<(.030 if it<3 else .018))
        weights=(good*view_weights)/(1.+(dist/loss)**2)
        matrices=A.transpose(0,2,1)*weights[:,None,:]
        G=matrices@A
        tol=np.diag([.002,.002,.002,.00002])
        speed=np.linalg.solve(G+tol,(matrices@b[:,:,None]))[:,:,0]
        speed[good.sum(1)<90]=0
        r+=np.clip(speed[:,3],-.085,.085)
        centers+=np.clip(speed[:,:3],-.004,.004)
        centers=np.clip(centers,-.014,.014)
    return np.degrees(r)%360.,centers
def predict(mesh,packet,a,x):
    origin,ray,z,ix,num=packet
    B=matrix(a);result=[]
    for i in range(0,len(a),12):
        M=B[i:i+12];C=x[i:i+12]
        query=np.concatenate(((origin[None]-C[:,None,:])@M,ray@M),axis=-1)
        dt=mesh.cast_rays(o.core.Tensor(query.astype('f')),nthreads=1)['t_hit'].numpy()
        diff=np.abs(dt-z[None,:]);loss=1000.*np.minimum(diff,.025)
        assert np.isfinite(loss).all()
        result.append(np.add.reduceat(loss,ix,axis=1)/num)
    return np.vstack(result)
def solve(k,v,views):
    angles=v['hypotheses'];start=v['primary_deg']
    assert start==angles[0] and not v['physical_execution_authorized']
    before=np.asarray(v['xyz_m'])
    packet=dict(asset=v['asset'],object_id=k,xyz_m=before,old_xyz_m=before,baseline_deg=start,baseline_alternatives=angles[1:],confirmed=v['confirmed'],used_views=v['used_views'],hypotheses=angles,primary_deg=start,changed=False,decision='stable_skip',mesh_hash=v['mesh_hash'],physical_execution_authorized=False)
    if not v['confirmed']:
        packet['decision']='hold_unconfirmed'
        return packet
    if len(angles)==1:return packet
    mesh,radius,low,high,h=shape(v['asset']);assert h==v['mesh_hash']
    sources=[pixels(views[name],before,radius,low,high)for name in v['used_views']]
    if len(sources)<2 or any(v is None for v in sources):
        packet['decision']='hold_insufficient'
        return packet
    # No absolute angle, world grid, scene ID or parking prior is used in the search.
    options=unique([*angles,*v.get('angle',[]),*[start+10.*j for j in range(36)]])
    p=compact(sources,0,340);fit=compact(sources,0,930);test=compact(sources,1,1290)
    theta,x=refine(mesh,p,options)
    theta=np.r_[start,theta];x=np.vstack((np.zeros((1,3)),x))
    train=predict(mesh,fit,theta,x)
    ix=train.mean(1).argsort();pick=[0]
    for j in ix:
        if j==0:continue
        if len(pick)==1 or all(delta(theta[j],theta[p])>5. for p in pick[1:]):pick.append(int(j))
        if len(pick)==22:break
    a=theta[pick];c=x[pick]
    first=train[pick].mean(1);hold=predict(mesh,test,a,c);second=hold.mean(1)
    best=int(first.argmin());gain=hold[0]-hold[best]
    useful=best>0 and first[0]-first[best]>.040 and second[0]-second[best]>.040
    supported=(gain>.012).sum()>=2 and np.median(gain)>0 and gain.min()>-.50
    spread=np.linalg.norm(c[best,:2])<.014 and abs(c[best,2])<.010
    take=bool(useful and supported and spread)
    chosen=best if take else 0
    response=dict(fit_deg=float(a[best]),candidate_shift_m=c[best],primary_deg=float(a[chosen]),xyz_m=before+c[chosen],initial_test_mm=float(second[0]),chosen_test_mm=float(second[chosen]),per_view_delta_mm=gain,angles=a,offsets=c,train_mm=first,test_mm=second,changed=take,decision='joint_update' if take else 'held_validation',candidates=len(options))
    if take:
        # Re-rank every competing yaw at the refined origin, retaining
        # near ties on either pixel split. Never borrow another origin to
        # collapse a symmetry in the reported candidate set.
        rivals=unique([a[chosen],*a,*angles])
        C=np.broadcast_to(c[chosen],(len(rivals),3))
        u=predict(mesh,fit,rivals,C).mean(1);w=predict(mesh,test,rivals,C).mean(1)
        ids=[0]
        for j in np.argsort(u+w):
            if all(delta(rivals[j],rivals[q])>5. for q in ids) and (u[j]<u[0]+.28 or w[j]<w[0]+.28):
                ids.append(int(j))
        response['hypotheses']=rivals[ids].tolist()
    packet.update(response)
    return packet
def run(folder,sid,mode):
    assert __debug__ and folder.parent==R and not (folder/sid/(mode+'.json')).exists()
    path=R/'v1yaw01'/sid/(mode+'.json');q=read(path)
    assert sha(ROOT/'scripts/v1_yawprobe.py')==q['code'] and sha(R/q['source'])==q['input']
    assert sid==q['scene'] and mode==q['mode']
    check=R/('v1rgb'+sid+'a')/sid
    raw={};cal=None
    if mode!='clean':
        f=R/('v1rig'+sid+'a')/(mode+'.json')
        assert read(f.parent/'sealed.json')['cases'][mode]==sha(f)
        cal=read(f)
    for z in q['records'].values():
        if len(z['hypotheses'])==1:continue
        for tag in z['used_views']:
            if tag in raw:continue
            f=check/(tag+'.npz')
            assert sha(f)==q['images'][tag]
            if cal is None:
                with np.load(f)as h:raw[tag]={k:h[k]for k in h}
            else:
                i=int(tag[1:]);raw[tag]=rig.apply(gain.sample(check,sid,i,mode),cal,i)
    res={k:solve(k,v,raw)for k,v in q['records'].items()}
    emit(folder/sid/(mode+'.json'),dict(scene=sid,mode=mode,records=res,source=sha(path),code=sha(Path(__file__)),physical_execution_authorized=False,scope='Conditional multistart point-to-plane refinement on a fixed set of prior RGB-D views. 14 mm XY and 10 mm Z trust region. The distinct ray subsets are not independent scenes.'))
    print('FIT',sid,mode,[(k,len(v['hypotheses']),round(float(v['primary_deg']),2),v['decision'])for k,v in res.items()if v['decision']!='stable_skip'],flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    for room in sys.argv[3:]:
        for case in sys.argv[2].split(','):
            run(base,room,case)
