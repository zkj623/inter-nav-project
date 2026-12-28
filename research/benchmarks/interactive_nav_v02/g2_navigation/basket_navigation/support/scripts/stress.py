"""CAD ray-cast sensitivity study, *separate* from the Isaac replay.
Object-only points, perfect separation, no clutter. Calibration perturbations are
a controlled experiment, not an estimate of any physical sensor's noise.
"""
from pathlib import Path
import json,os,argparse,sys,time
import numpy as np
from scipy.spatial.transform import Rotation
from perception import templates,first_view,infer_cluster,rotation,coarse_group,near_sample
from pose_eval import write_csv,periodic
import open3d as o3d

def ray_model(asset):
    mesh=o3d.t.geometry.TriangleMesh()
    with np.load(asset) as raw:
        vertices=raw['vertices'].astype('f4'); triangles=raw['faces'].astype('u4')
    sc=o3d.t.geometry.RaycastingScene(nthreads=1)
    sc.add_triangles(o3d.core.Tensor(vertices),o3d.core.Tensor(triangles))
    return sc
def project(scene,a,z,phase,rng,center,shift):
    frames=[]
    for idx in range(3):
        b=phase+2*np.pi*idx/3+rng.normal(0,.08)
        d=rng.uniform(1.15,2.05);eye=np.array([d*np.cos(b),d*np.sin(b),rng.uniform(.95,1.45)])
        rays=scene.create_rays_pinhole(fov_deg=77.,center=np.array([0.,0.,.5*z]),eye=eye,up=np.array([0.,0.,1.]),width_px=400,height_px=250)
        depth=scene.cast_rays(rays,nthreads=1)['t_hit'].numpy()
        hit=np.isfinite(depth);rr=rays.numpy()[hit]
        obj=rr[:,:3]+rr[:,3:]*depth[hit,None]
        obj=obj[obj[:,2]>.045]
        if len(obj)<40:raise ValueError('Insufficient surface')
        keep=rng.random(len(obj))>.18
        obj=obj[keep]
        # 4 mm axial noise, 18% independent depth dropout; then optional rigid camera error.
        unit=(obj-eye)/np.linalg.norm(obj-eye,axis=1)[:,None]
        noisy=obj+unit*rng.normal(0,.004,(len(obj),1))
        points=noisy@rotation(a).T+center
        drift=Rotation.from_rotvec(np.deg2rad(rng.normal(0,.35,3))).as_matrix()
        corrupted=(noisy-eye)@drift.T@rotation(a).T+eye@rotation(a).T+center+rng.normal(0,.008,3)+shift
        frames.append((points,corrupted))
    return frames

def evaluate(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(args.seed)
    root=Path(os.environ['G2_MODEL_ROOT'])/'object_assets'
    bank=templates(root,Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    rows=[]
    for name in sorted(bank):
        scene=ray_model(root/(name+'.npz'))
        extent=bank[name][2]
        axis=bool(max(extent[:2])/min(extent[:2])>1.05)
        for episode in range(args.n):
            a=rng.uniform(-180,180)
            center=np.r_[rng.uniform(-2,2,2),rng.uniform(0,.02)]
            raw=project(scene,a,extent[2],rng.uniform(-np.pi,np.pi),rng,center,rng.normal(0,.003,3))
            for condition,noise in [('depth',0),('calibration',1)]:
                frames={i:{'points':q[noise]} for i,q in enumerate(raw)}
                p=np.vstack([v['points'] for v in frames.values()])
                cluster={'frames':frames,'points':p}
                ref=first_view(cluster,bank);hyp=infer_cluster(cluster,bank)
                single=infer_cluster({'frames':{0:frames[0]},'points':frames[0]['points']},bank)
                row=dict(asset=name,episode=episode,condition=condition,yaw=a,aspect_axis=int(axis))
                for model,d in [('centroid',ref),('single_fit',single),('multi',hyp)]:
                    choice=d['asset'];size=bank[choice][2]
                    angle=d['yaw']+90.*int(size[1]>size[0]) if model!='centroid' else d['box_yaw']
                    row.update({model+'_goal':choice,model+'_correct':int(choice==name),model+'_group':int(coarse_group(choice)==coarse_group(name)),model+'_xy_mm':float(1000*np.linalg.norm(np.array(d['xy'])-center[:2])),model+'_axis_deg':periodic(angle,a+90*int(extent[1]>extent[0]),180) if axis else None})
                row['multi_raw_yaw_deg']=periodic(hyp['yaw'],a,360)
                row['fit_mm']=hyp['fit_m']*1000
                row['ambiguous']=int(bool(hyp['other_yaws_deg']))
                rows.append(row)
        print('finished',name,len(rows),flush=True)
        write_csv(out/'trials.csv',rows)
    summary={}
    for c in ['depth','calibration']:
        k=[r for r in rows if r['condition']==c];q={}
        for model in ('centroid','single_fit','multi'):
            a=np.array([r[model+'_xy_mm'] for r in k]);t=np.array([r[model+'_axis_deg'] for r in k if r['aspect_axis']])
            q[model]=dict(n=len(k),asset=sum(r[model+'_correct'] for r in k),category=sum(r[model+'_group'] for r in k),median_xy_mm=np.median(a),p90_xy_mm=np.percentile(a,90),xy_under_20mm=int(sum(a<20)),axis_n=len(t),axis_median_deg=np.median(t),axis_p90_deg=np.percentile(t,90))
        q['orientation']=dict(raw_360_over_90=sum(r['multi_raw_yaw_deg']>90 for r in k),ambiguities=sum(r['ambiguous'] for r in k))
        summary[c]=q
    summary['source']='CAD-only Open3D raycasts, known mask. Same assets; randomized yaw/translation. Axial noise 4mm, 18% dropout. Calibration adds each-camera 8mm and 0.35deg per axis plus 3mm common translation per axis.'
    summary['seed']=args.seed
    (out/'sensitivity.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--n',type=int,default=10);p.add_argument('--seed',type=int,default=20261220);evaluate(p.parse_args())
