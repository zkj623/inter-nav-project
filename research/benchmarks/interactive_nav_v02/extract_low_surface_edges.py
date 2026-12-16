"""Project sub-1.5cm collision-surface edges for endpoint selection only."""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from pxr import Usd, UsdGeom, UsdPhysics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--scene',required=True);a=ap.parse_args()
    root=a.runtime/a.scene;g=dict(np.load(root/'evaluation_grid.npz'));r=float(g['resolution']);stage=Usd.Stage.Open(str(root/'physics_only.usdc'));cache=UsdGeom.XformCache();edges=np.zeros(g['floor'].shape,bool);sources=[]
    for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if not str(prim.GetPath()).startswith('/World/Environment/') or not prim.IsA(UsdGeom.Mesh):continue
        owner=prim;enabled=False
        while owner and str(owner.GetPath()).startswith('/World/Environment'):
            if owner.HasAPI(UsdPhysics.CollisionAPI):enabled=UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is not False;break
            owner=owner.GetParent()
        if not enabled:continue
        mesh=UsdGeom.Mesh(prim);v=np.asarray(mesh.GetPointsAttr().Get(),float)
        if v.ndim!=2 or not len(v):continue
        mat=np.asarray(cache.GetLocalToWorldTransform(prim));v=v@mat[:3,:3]+mat[3,:3]
        if v[:,2].min()>.015 or v[:,2].max()<=.004:continue
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());tri=[];off=0
        if (counts==3).all():tri=ids.reshape(-1,3)
        else:
            for n in counts:
                face=ids[off:off+n];off+=n;tri.extend((face[0],face[j],face[j+1]) for j in range(1,n-1))
            tri=np.asarray(tri,dtype=int)
        if not len(tri):continue
        vv=v[tri];hi=vv[:,:,2].max(1);keep=(hi>.004)&(hi<=.015)
        if not keep.any():continue
        mask=np.zeros(edges.shape,np.uint8)
        for polygon in np.rint((vv[keep,:,:2]-g['origin'])/r).astype(np.int32):cv2.fillConvexPoly(mask,polygon,1)
        mask=mask.astype(bool);boundary=mask&~ndi.binary_erosion(mask,structure=np.ones((3,3)))
        edges|=boundary;sources.append({'prim':str(prim.GetPath()),'edge_cells':int(boundary.sum())})
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/(a.scene+'.npz'),blocked=edges,origin=g['origin'],resolution=r)
    (a.out/(a.scene+'.json')).write_text(json.dumps({'height_band_m':[.004,.015],'scope':'Candidate exclusion at very low physical surface edges. Official evaluation occupancy is unchanged. Flat surface interiors are not excluded.','sources':sources},indent=2))
    print(a.scene,'edge cells',int(edges.sum()),'meshes',len(sources))

if __name__=='__main__':main()
