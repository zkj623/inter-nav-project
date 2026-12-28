"""Optional known-instance point-to-plane refiner. No yaw snapping.
The local optimizer estimates XYZ, roll, pitch, yaw and returns plausible
alternative orientations rather than suppressing geometric symmetries.
"""
from pathlib import Path
import json,os,sys
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from perception import rotation,near_sample,envelope,register,shape
from pose_eval import write_csv
from stress import ray_model
import open3d as o3d
LIB=Path(os.environ['G2_MODEL_ROOT'])/'object_assets'
@lru_cache(20)
def surface(name):return ray_model(LIB/(name+'.npz'))
def nearest(scene,p):
    q=scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(p,'f4')),nthreads=1)
    return q['points'].numpy().astype(float),q['primitive_normals'].numpy().astype(float)
def refine(cloud,name,init,iterations=17,allow_lift=False):
    points=np.asarray(cloud,float)
    # Deterministic sampling, spatially uniform input recommended.
    rng=np.random.default_rng(244)
    points=points[rng.choice(len(points),min(len(points),1350),replace=False)]
    scene=surface(name)
    choices=[float(init['yaw']),*init.get('other_yaws_deg',[])]
    sols=[]
    for angle in choices:
        R=rotation(angle);x=np.array(init['xyz'],float)
        if allow_lift:
            sz=shape(str(LIB/(name+'.npz')))[2]
            x[2]=float(np.quantile(points[:,2],.995)-sz[2])
        for j in range(iterations):
            local=(points-x)@R
            corr,n=nearest(scene,local)
            length=np.linalg.norm(corr-local,axis=1)
            finite=np.isfinite(n).all(1)&np.isfinite(corr).all(1)&(np.linalg.norm(n,axis=1)>.5)
            if finite.sum()<30:raise ValueError('Too few finite surface normals for '+name)
            use=finite&(length<=max(.006,np.quantile(length[finite],.91)))
            n=n[use]@R.T
            diff=(corr[use]-local[use])@R.T
            q=corr[use]@R.T
            A=np.c_[np.cross(q,n),n]
            residual=(n*diff).sum(axis=1)
            weights=np.minimum(1.,(.014 if j<7 else .005)/np.maximum(abs(residual),1e-7))
            lhs=A.T@(weights[:,None]*A)+np.diag([.018]*3+[.05]*3)
            rhs=-A.T@(weights*residual)
            twist=np.linalg.solve(lhs,rhs)
            step=min(1.,.09/max(np.linalg.norm(twist[:3]),1e-9),.022/max(1e-9,np.linalg.norm(twist[3:])))
            assert np.isfinite(twist).all()
            dR=Rotation.from_rotvec(step*twist[:3]).as_matrix()
            R=dR@R;x+=step*twist[3:]
            if np.linalg.norm(twist)<1e-5:break
        model=(points-x)@R
        q,n=nearest(scene,model)
        residual=np.linalg.norm(q-model,axis=1)
        score=float(np.minimum(residual,.035).mean())
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=x
        sols.append(dict(T_world_object=T.tolist(),xyz_m=x.tolist(),quat_xyzw=Rotation.from_matrix(R).as_quat().tolist(),rpy_deg=Rotation.from_matrix(R).as_euler('xyz',degrees=True).tolist(),fit_m=score,normal_world=R[:,2].tolist(),support=float((residual<.008).mean())))
    sols.sort(key=lambda s:s['fit_m'])
    return dict(primary=sols[0],alternatives=[s for s in sols[1:] if s['fit_m']<sols[0]['fit_m']+.0015])
def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(a@b,-1.,1.))))
def err(R,x,R0,x0,asset):
    shapecloud=shape(str(LIB/(asset+'.npz')))[0][::14]
    observed=shapecloud@R.T+x
    local=(observed-x0)@R0
    nearest_point,_=nearest(surface(asset),local)
    return dict(position_mm=1000*np.linalg.norm(x-x0),normal_deg=angle(R[:,2],R0[:,2]),raw_rotation_deg=float(np.degrees(Rotation.from_matrix(R0.T@R).magnitude())),surface_mm=1000*np.linalg.norm(local-nearest_point,axis=1).mean())
def sample(name,yaw,tilt,phi,rng):
    sz=shape(str(LIB/(name+'.npz')))[2]
    up=Rotation.from_rotvec(np.deg2rad(tilt)*np.array([np.cos(phi),np.sin(phi),0])).as_matrix()
    R=up@rotation(yaw)
    x0=np.r_[rng.uniform(-1.,1.,2),rng.uniform(.0,.018)]
    # Shift to rest on the lowest point. This is object-only geometry, not a stable physics pose.
    with np.load(LIB/(name+'.npz')) as f:x0[2]-=(f['vertices']@R[2]).min()
    views=[]
    for i in range(3):
        b=phi+2*np.pi*i/3+rng.uniform(-.1,.1)
        r=rng.uniform(1.25,2.)
        eye=x0+[r*np.cos(b),r*np.sin(b),rng.uniform(.88,1.45)]
        rays=surface(name).create_rays_pinhole(fov_deg=76,center=np.array([0.,0.,sz[2]*.5]),eye=(eye-x0)@R,up=np.array([0.,0.,1.])@R,width_px=416,height_px=260)
        z=surface(name).cast_rays(rays,nthreads=1)['t_hit'].numpy()
        ok=np.isfinite(z)&(rng.random(z.shape)>.18)
        rr=rays.numpy()[ok]
        pts=(rr[:,:3]+rr[:,3:]*z[ok,None])@R.T+x0
        pts=pts[pts[:,2]>.045]
        direction=pts-eye;direction/=np.linalg.norm(direction,axis=1)[:,None]
        pts+=direction*rng.normal(0,.004,(len(pts),1))
        views.append(pts)
    return np.vstack(views),R,x0
def stress(out,count=8):
    out.mkdir(parents=True,exist_ok=False)
    seed=20261221;rng=np.random.default_rng(seed)
    rows=[]
    for name in sorted(json.loads((Path(os.environ['BENCH'])/'fixtures/object_catalog.json').read_text())['active_assets']):
        model=shape(str(LIB/(name+'.npz')))
        for k in range(count):
            xyz,R0,x0=sample(name,rng.uniform(-180,180),rng.uniform(4,16),rng.uniform(-np.pi,np.pi),rng)
            center,_,_=envelope(xyz)
            init=register(xyz,model,center)
            fit=refine(xyz,name,init)
            q=np.asarray(fit['primary']['T_world_object'])
            row=dict(asset=name,case=k,points=len(xyz),alternative_count=len(fit['alternatives']),fit_m=fit['primary']['fit_m'])
            for tag,R,x in [('upright',rotation(init['yaw']),np.array(init['xyz'])),('sixd',q[:3,:3],q[:3,3])]:
                for j,v in err(R,x,R0,x0,name).items():row[tag+'_'+j]=float(v)
            rows.append(row)
        print(name,len(rows),np.median([r['sixd_normal_deg'] for r in rows[-count:]]),flush=True)
        write_csv(out/'trials.csv',rows)
    report={'seed':seed,'n':len(rows),'protocol':'Known identity, separate object-only Open3D ray casts, three cameras, uniform 4..16 deg inclination, 4mm axial noise and 18% point dropout. Same original 15 assets. 6DoF is a local refinement; the initial solution and alternatives come from upright registration. Surface distance is one-way CAD points to true mesh. Not physical validation.'}
    for mode in ['upright','sixd']:
        stat={}
        for suffix in ['position_mm','normal_deg','raw_rotation_deg','surface_mm']:
            values=np.array([r[mode+'_'+suffix] for r in rows])
            stat[suffix]=dict(median=float(np.median(values)),p90=float(np.percentile(values,90)),maximum=float(values.max()))
        stat.update(within_5deg=sum(r[mode+'_normal_deg']<5 for r in rows),rot_over_90=sum(r[mode+'_raw_rotation_deg']>90 for r in rows))
        report[mode]=stat
    (out/'sensitivity.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report))
def actual(dataset,geo,out,scenes):
    out.mkdir(parents=True,exist_ok=True)
    from perception import foreground
    for sid in scenes:
        dest=out/(sid+'.json')
        if dest.exists():continue
        detections=json.loads((geo/(sid+'.json')).read_text())
        clusters=foreground(dataset/sid,Path(os.environ['ROOT'])/'env/priors'/(sid+'.npz'))
        rows=[]
        for i,(c,d) in enumerate(zip(clusters,detections,strict=True)):
            init=d['multi']
            sol=refine(c['points'],init['asset'],init)
            rows.append(dict(cluster=i,asset=init['asset'],accepted=d['accepted'],**sol))
        dest.write_text(json.dumps(rows,indent=2,allow_nan=False))
        print('6DOF',sid,[(r['asset'],np.round(r['primary']['rpy_deg'],2).tolist()) for r in rows],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='stress':stress(Path(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='actual':actual(*map(Path,sys.argv[2:5]),sys.argv[5:])
