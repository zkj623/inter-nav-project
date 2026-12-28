"""Local geometry verification from a calibrated synthetic range head.
Only depth, camera intrinsics, and base pose enter perception. The PhysX hit
actor is used solely to discard robot returns. Never supply primitive labels.
"""
from pathlib import Path
import os,sys,json,math
import numpy as np
from scipy.spatial import cKDTree
from perception import rotation,single_frame,templates,infer_cluster,near_sample
ROOT=Path(os.environ['ROOT'])
def scan(query,packet_dir,frame,pos,R,pitch,width=256,height=160):
    # Calibrated virtual range camera mounted just ahead of the robot body.
    packet_dir.mkdir(parents=True,exist_ok=True)
    eye=pos+R@np.array([.40,0.,1.33])
    down=np.deg2rad(pitch)
    look=R@np.array([np.cos(down),0.,-np.sin(down)])
    right=R@np.array([0.,-1.,0.])
    axes=np.column_stack((right,np.cross(look,right),look))
    f=width*.77;cx=width*.5;cy=height*.5
    K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    v,u=np.mgrid[:height,:width]
    optical=np.stack([(u+.5-cx)/f,(v+.5-cy)/f,np.ones_like(u)],axis=-1).reshape(-1,3)
    lengths=np.linalg.norm(optical,axis=1)
    directions=(optical/lengths[:,None])@axes.T
    depth=np.full(len(directions),np.inf,'f4')
    origin=tuple(eye)
    for k,d in enumerate(directions):
        h=query.raycast_closest(origin,tuple(d),3.25)
        if not h.get('hit') or str(h.get('rigidBody','')).startswith('/robot') or str(h.get('collision','')).startswith('/robot'):continue
        depth[k]=np.dot(np.array(h['position'])-eye,look)
    dest=packet_dir/('v%02d.npz'%frame)
    np.savez_compressed(dest,K=K,depth_m=depth.reshape(height,width),camera_to_world=axes,eye=eye)
    print('RANGE_SCAN',dest.name,pitch,int(np.isfinite(depth).sum()),flush=True)
    return dest
def estimate(files,xy_prior,asset,yaw,profile='verify'):
    # Association gate relative to a perception-derived guess, no simulator pose.
    bank=templates(Path(os.environ['G2_MODEL_ROOT'])/'object_assets',Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    size=np.array(bank[asset][2])
    radius=float(np.linalg.norm(size[:2])*.5+.06)
    frames={};all_points=[]
    for j,path in enumerate(files):
        xyz,uv=single_frame(path,j)
        ok=(np.linalg.norm(xyz[:,:2]-xy_prior,axis=1)<radius)&(xyz[:,2]<size[2]+.08)
        sample=xyz[ok]
        if len(sample)<100:continue
        all_points.append(sample);frames[j]=dict(points=sample,n=len(sample))
    if not all_points:return dict(status='unobserved',accepted=False)
    full=np.vstack(all_points)
    _,idx=np.unique(np.floor(full/.005).astype(int),axis=0,return_index=True)
    p=full[idx]
    cluster=dict(points=p,frames=frames)
    solution=infer_cluster(cluster,bank)
    models=[solution['yaw'],*solution.get('other_yaws_deg',[])]
    directional_error=min(abs((a-yaw+180)%360-180) for a in models)
    delta=np.linalg.norm(np.array(solution['xy'])-xy_prior)
    ok=(solution['asset']==asset and solution['fit_m']<.012 and delta<(.035 if profile=='verify' else .07))
    # The wooden stool is four-fold in geometry. Report agreement without forcing orientation.
    return dict(status='consistent' if ok else 'reobserve',accepted=bool(ok),xy_prior_m=list(map(float,xy_prior)),xy_residual_m=float(delta),min_heading_error_deg=directional_error,estimate=solution,source='calibrated virtual PhysX depth head, camera-axis depth, excluding robot self-returns')
def reroute(plan,layers,estimate,base):
    from refine_exit import viable,weight_route,kernel_union,view,stamp,FOUR,R,ndi
    p=estimate['estimate'];a=p['asset']
    with np.load(layers) as z:
        origin=z['origin'];wide=z['wide_room'].copy()
    cell=lambda point:tuple(np.rint((np.array(point)[:2]-origin)/R).astype(int)[::-1])
    s=cell(base);g=cell(plan['goal']);target=cell(p['xy'])
    k=kernel_union(a,p['yaw'],view(a,plan['pick']['base_yaw_deg'],'standby'))
    for pad in (2,1,0):
        guard=ndi.binary_dilation(k,structure=FOUR,iterations=pad) if pad else k
        grid=wide&~stamp(wide.shape,guard,target)
        if viable(grid,s,g):
            path,way,margin=weight_route(grid,s,g)
            return dict(found=True,additional_pad=pad,min_clearance_m=margin,path=(origin+path[:,::-1]*R).round(5).tolist(),waypoints=(origin+way[:,::-1]*R).round(5).tolist())
    return dict(found=False)
