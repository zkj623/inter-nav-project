"""Diagnostic projection of collision-enabled static meshes in V1.
Exclude the robot, movable objects and the current task metadata.
The two visibility cases separate invisible physics from display geometry.
No projection can substitute for a simulated contact check.
"""
import os,sys,math,json,csv,hashlib
from pathlib import Path
from collections import Counter
import numpy as np, cv2
from scipy import ndimage as ndi
from pxr import Usd,UsdGeom,UsdPhysics
from v1_release import V,R,ROOT,sha,emit,table,read
cv2.setNumThreads(1)
def triangles(mesh):
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),int)
    ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
    if counts.ndim!=1 or not len(counts):return np.empty((0,3),int)
    if (counts==3).all():return ids.reshape(-1,3)
    rows=[];off=0
    for n in counts:
        face=ids[off:off+n];off+=n
        for i in range(1,n-1):rows.append((face[0],face[i],face[i+1]))
    return np.array(rows,int).reshape(-1,3)
def bodies(usd):
    stage=Usd.Stage.Open(str(usd))
    cache=UsdGeom.XformCache()
    for x in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not x.IsA(UsdGeom.Mesh) or not str(x.GetPath()).startswith('/World/Environment/'):continue
        owner=x
        while owner and str(owner.GetPath()).startswith('/World/Environment') and not owner.HasAPI(UsdPhysics.CollisionAPI):owner=owner.GetParent()
        if not owner or not owner.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is False:continue
        m=UsdGeom.Mesh(x);v=np.asarray(m.GetPointsAttr().Get(),float)
        if v.ndim!=2 or not len(v):continue
        mat=np.asarray(cache.GetLocalToWorldTransform(x));v=v@mat[:3,:3]+mat[3,:3]
        if v[:,2].min()>1.80 or v[:,2].max()<=.015:continue
        f=triangles(m)
        if not len(f):continue
        visible=UsdGeom.Imageable(x).ComputeVisibility()!=UsdGeom.Tokens.invisible
        yield str(owner.GetPath()),str(x.GetPath()),visible,v,f
def build(sid,dest):
    public=R/'release01/inputs'/(sid+'.npz')
    scene=V/sid/'physics_only.usdc'
    with np.load(public) as z:
        pitch=float(z['resolution']);origin=z['origin'];blocked=z['blocked'];nominal=z['nominal']
        assert abs(pitch-.03)<1e-6
    full=np.zeros_like(blocked,dtype='uint8');high=full.copy();low=full.copy();hidden=full.copy();visible=full.copy()
    stats=[];totals=Counter()
    dest.mkdir(parents=True)
    for owner,name,shown,v,f in bodies(scene):
        faces=v[f]
        z0=faces[:,:,2].min(1);z1=faces[:,:,2].max(1)
        active=(z0<1.8)&(z1>.015)
        if not active.any():continue
        uv=np.rint((v[:,:2]-origin)/.03).astype('i4')
        lo=uv.min(0).clip(0);hi=np.minimum(uv.max(0)+1,full.shape[::-1])
        if not np.all(hi>lo):continue
        loc=tuple(slice(int(x),int(y)) for x,y in zip(lo[::-1],hi[::-1]))
        main=(z0<1.8)&(z1>.12)
        shallow=(z0<.12)&(z1>.015)&(z1<=.12)
        m=np.zeros_like(full[loc]);uv=uv-lo
        for idx in uv[f[main]]:cv2.fillConvexPoly(m,idx,1)
        full[loc]|=m
        if shown:visible[loc]|=m
        else:hidden[loc]|=m
        n=int((m.astype(bool)&~blocked[loc]).sum())
        n2=int((m.astype(bool)&nominal[loc]).sum())
        if n:
            stats.append(dict(actor=owner,mesh=name,visible=int(shown),z0=float(v[:,2].min()),z1=float(v[:,2].max()),pixels=int(m.sum()),unblocked=n,nominal_centers=n2))
        for idx in uv[f[main&(z1>.65)]]:cv2.fillConvexPoly(high[loc],idx,1)
        for idx in uv[f[shallow]]:cv2.fillConvexPoly(low[loc],idx,1)
        totals['meshes']+=1;totals['triangles']+=int(main.sum());totals['hidden_meshes']+=int(not shown)
    assert totals['meshes']>0 and np.array_equal(full,visible|hidden)
    if stats:table(dest/'extra.csv',stats)
    metrics={}
    for k,v in [('full',full),('high',high),('low',low),('hidden',hidden),('visible',visible)]:
        mask=v.astype(bool)
        metrics[k]=dict(pixels=int(v.sum()),outside=int((mask&~blocked).sum()),inside_nominal=int((mask&nominal).sum()),impacted_centers=int(((ndi.distance_transform_edt(~mask)*.03<=.36)&nominal).sum()))
    np.savez_compressed(dest/'static.npz',full=full.astype(bool),high=high.astype(bool),low=low.astype(bool),hidden=hidden.astype(bool),visible=visible.astype(bool),origin=origin,resolution=.03)
    emit(dest/'summary.json',dict(scene=sid,baseline=sha(public),physics=sha(scene),derived=sha(dest/'static.npz'),metrics=metrics,counts=dict(totals),script=sha(Path(__file__)),physical_execution_authorized=False,scope='Projection of USD triangles from collision API owners including instance proxies. Full band overlaps 0.12 to 1.80 m. High band overlaps 0.65 to 1.80 m. Low band has top vertex between 15 and 120 mm. These are diagnostic masks and may conservatively include triangles from non-colliding geometry.'))
    print('SURFACE',sid,totals['meshes'],metrics['full']['outside'],metrics['full']['inside_nominal'],metrics['hidden']['inside_nominal'],flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve()
    assert dest.parent==R and __debug__
    for sid in sys.argv[2:]:
        assert sid in ['S%02d'%i for i in range(1,11)]
        build(sid,dest/sid)
