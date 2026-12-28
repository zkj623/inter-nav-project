"""Static map adapter. No episodes or sensor labels. Refine marginal grid cells by projected mesh distance."""
import sys,os
import numpy as np, cv2
from scipy import ndimage as ndi
from v1_release import ROOT,R,read,sha,emit
from v1_surface import bodies
from bk_source import V
from pathlib import Path
def project_distance(pts,tri):
 # Conservative 2D Euclidean distance to the projected static collision mesh.
 # Every face touching the planning height range is retained in its entirety.
 u=tri[:,:,:2];v=np.roll(u,-1,axis=1);edge=v-u
 d=(edge*edge).sum(2)
 lo=u.min(1);hi=u.max(1)
 def single(p):
  keep=np.all((lo<=p+.42)&(hi>=p-.42),axis=1)
  if not keep.any():return .42
  diff=p-u[keep];e=edge[keep]
  area=diff[:,:,0]*e[:,:,1]-diff[:,:,1]*e[:,:,0]
  if np.any((area.min(1)>1e-12)|(area.max(1)<-1e-12)):return 0.
  t=np.clip((diff*e).sum(2)/np.maximum(1.e-18,d[keep]),0.,1.)
  return np.linalg.norm(diff-e*t[:,:,None],axis=2).min()
 return np.array([single(p)for p in pts])

def roof(v,f,space=.003):
 # Barycentric upper envelope on a fine interior raster. Do not infer edge traversability from this test.
 lo=v.min(0);hi=v.max(0)
 X=np.arange(lo[0]+space/2,hi[0],space);Y=np.arange(lo[1]+space/2,hi[1],space)
 Z=np.zeros((len(Y),len(X)));U=Z.copy()
 for a,b,c in v[f]:
  normal=np.cross(b-a,c-a)
  if abs(normal[2])<1e-13 or max(a[2],b[2],c[2])<=.001:continue
  x0,y0,z0=np.minimum(np.minimum(a,b),c)
  x1,y1,z1=np.maximum(np.maximum(a,b),c)
  i=slice(np.searchsorted(X,x0),np.searchsorted(X,x1,side='right'))
  j=slice(np.searchsorted(Y,y0),np.searchsorted(Y,y1,side='right'))
  u=X[None,i]-a[0];w=Y[j,None]-a[1]
  s=(u*(c[1]-a[1])-w*(c[0]-a[0]))/normal[2]
  t=(w*(b[0]-a[0])-u*(b[1]-a[1]))/normal[2]
  z=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2])
  sel=(s>=0)&(t>=0)&(s+t<=1)&(z>Z[j,i])
  Z[j,i][sel]=z[sel]
  U[j,i][sel]=abs(normal[2])/np.linalg.norm(normal)
 # +/-45mm excludes the boundary from continuous interior support tests.
 interior=(X[None,:]>lo[0]+.045)&(X[None,:]<hi[0]-.045)&(Y[:,None]>lo[1]+.045)&(Y[:,None]<hi[1]-.045)
 return dict(area_m2=float((Z>.002).sum()*space**2),step_m=space,coverage=float((Z>.002).mean()),interior_samples=int(interior.sum()),interior_support_coverage=float((Z[interior]>.002).mean()),interior_normal_above_90pct=float((U[interior]>.9).mean()),interior_height_m=np.quantile(Z[interior],[0.,.02,.5,.98,1.]).tolist(),interior_normal_z=np.quantile(U[interior],[0.,.02,.5,.98,1.]).tolist())

def survey(sid):
    src=R/'v1bands01'/sid
    dest=R/'autogeometry1'/sid
    dest.mkdir(parents=True,exist_ok=True)
    z=dict(np.load(src/'four.npz'));low=z['low'];origin=z['origin']
    base=dict(np.load(R/'release01/inputs'/(sid+'.npz')))
    full=z['obstacle_bands'].any(0)
    static=V/sid/'physics_only.usdc'
    assert sha(src/'four.npz')==read(src/'summary.json')['array']
    retained=np.zeros_like(low,'u1'); mats=np.zeros_like(retained)
    triangles=[];floors=[]
    for name,path,shown,v,f in bodies(static):
        lo=v.min(0);hi=v.max(0)
        tr=v[f];a=tr[:,:,2].min(1);b=tr[:,:,2].max(1)
        ok=(a<1.80)&(b>.015)
        if not ok.any():continue
        # Broad, thin surfaces with a nearly horizontal, solid top can support wheels.
        chosen=False
        if abs(lo[2])<.002 and hi[2]<=.023 and np.prod((hi-lo)[:2])>1. and min((hi-lo)[:2])>.45:
            stats=roof(v,f)
            chosen=stats['coverage']>.95 and stats['interior_support_coverage']>.999 and stats['interior_normal_above_90pct']>.99
            if chosen:floors.append(dict(bbox=[lo,hi],stats=stats))
        if not chosen:triangles.append(tr[ok,:,:2])
        uv=np.rint((v[:,:2]-origin)/.03).astype('i4')
        for poly in uv[f[(a<.12)&(b>.015)&(b<=.12)]]:cv2.fillConvexPoly(mats if chosen else retained,poly,1)
    assert np.array_equal((mats|retained).astype(bool),low)
    fix=base['blocked']|full|retained.astype(bool)
    dist=ndi.distance_transform_edt(~fix)*.03
    unknown=base['blocked']&~(full|low)
    candidate=base['nominal']&(dist>=.33)&(dist<=.36)&(ndi.distance_transform_edt(~unknown)*.03>.36)
    ids=np.argwhere(candidate)
    pts=origin+.03*ids[:,::-1]
    margin=np.full(len(ids),.42)
    for tr in triangles:
        mask=np.all((pts>=tr.min((0,1))-.42)&(pts<=tr.max((0,1))+.42),axis=1)&(margin>.36)
        if mask.any():margin[mask]=np.minimum(margin[mask],project_distance(pts[mask],tr))
    usable=dist>.36
    good=ids[margin>.360001]
    usable[tuple(good.T)]=True
    np.savez_compressed(dest/'layout.npz',passage=usable,support=mats.astype(bool)&~retained.astype(bool),retained=retained.astype(bool),wall=fix,edge=dist,exact=good)
    emit(dest/'info.json',dict(code=sha(Path(__file__)),raw=sha(static),map=sha(dest/'layout.npz'),floors=floors,added=len(good)))
    print('READY',sid,len(floors),len(good))
if __name__=='__main__':survey(sys.argv[1])
