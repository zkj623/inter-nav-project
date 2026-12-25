"""Prepare the real GRScenes S01 physics layer in a local frame chosen by the planner.
No contact simplification. Export data-side overlay only, keeping source layers read-only.
"""
import os,sys,json,math,hashlib,time
from pathlib import Path
import numpy as np
from pxr import Usd,Sdf,Gf,UsdGeom,UsdPhysics
sys.path.insert(0,str(Path(os.environ['LAB'])/'scripts'))
from dataset import save,read,sha,L,TR,TARGET
from bridge import rotation
PRE=Path(os.environ['PRE'])
BASE=PRE/'src/basket_v1/research/benchmarks/interactive_nav_v02'
SCENES=Path(os.environ['G2_SCENES'])
sys.path[:0]=[str(BASE/'g2_navigation'),str(PRE/'src/rsi')]
from restore_g2_visuals import restore_original_visuals

def prepare(tid,dest):
    assert tid in ('S02-T05','S06-T06')
    sid=tid[:3]
    src=SCENES/sid
    lock=read(BASE/'basket_test/runtime_files_sha256.json')
    assert all(sha(src/f)==lock[sid+'/'+f]for f in ('physics_only.usdc','scene.usda'))
    root=L/'results'
    gate=read(root/'gate/tasks'/(tid+'.json'))
    # Offline training render only at verified nominal geometry. Never authorize motion.
    import csv
    row=next(x for x in csv.DictReader((root/'sweep/review.csv').open()) if x['task']==tid)
    assert row['nominal']=='1' and row['orientation']=='primary' and not gate['physical_execution_authorized']
    assert gate['status']=='hold_for_geometry'  # pose perturbations not certified
    q=read(PRE/'results/bcpt07/all/tasks'/(tid+'.json'))
    b=q['contacts'][gate['track']]
    assert b['asset']==TARGET and b['status']=='ordered_review'
    base=np.array(gate['nominal_xy_m'])
    heading=gate['nominal_yaw_deg']
    rot=rotation(math.radians(heading))
    source=Usd.Stage.Open(str(src/'physics_only.usdc'))
    assert source.GetDefaultPrim().GetPath().pathString=='/World'
    dest.mkdir(parents=True,exist_ok=False)
    output=dest/'room.usdc'
    stage=Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths=[str(src/'physics_only.usdc')]
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.GetPrimAtPath('/World/PhysicsScene').SetActive(False)
    env=stage.GetPrimAtPath('/World/Environment')
    before=np.asarray(UsdGeom.Xformable(env).ComputeLocalToWorldTransform(0))
    mat=np.eye(4); mat[:2,:2]=rot.T;mat[:2,3]=-rot.T@base
    UsdGeom.Xformable(env).MakeMatrixXform().Set(Gf.Matrix4d((before@mat.T).tolist()))
    assert np.allclose(UsdGeom.Xformable(env).ComputeLocalToWorldTransform(0),before@mat.T,atol=1.e-7)
    actors=[];reference=[]
    for p in stage.GetPrimAtPath('/World/Objects').GetChildren():
        assert p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
        assert not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
        assert float(UsdPhysics.MassAPI(p).GetMassAttr().Get())==1.
        x=UsdGeom.Xformable(p)
        w=np.asarray(x.ComputeLocalToWorldTransform(0))
        loc=w@mat.T
        xy=w[3,:2]
        a=math.degrees(math.atan2(loc[0,1],loc[0,0]))
        from scipy.spatial.transform import Rotation
        quat=Rotation.from_matrix(loc[:3,:3].T).as_quat()
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(*loc[3,:3]))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(quat[3],Gf.Vec3d(*quat[:3])))
        x.AddScaleOp().Set(Gf.Vec3f(1.0))
        assert np.allclose(loc,np.asarray(x.ComputeLocalToWorldTransform(0)),atol=1e-7)
        actors.append(dict(path=str(p.GetPath()),xyz=loc[3,:3],yaw=a,xy_world=xy,dist=math.dist(xy,b['xy'])))
        reference.append(loc)
    actors.sort(key=lambda x:x['dist'])
    assert len(actors)==3 and actors[0]['dist']<.035 and actors[1]['dist']>.25
    assert math.dist(actors[0]['xyz'][:2],[.6224804993192541,0.])<.005
    ncol=0
    for p in stage.Traverse():
        name=str(p.GetPath())
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            ncol+=1
        if p.IsA(UsdGeom.Imageable):
            hidden=any(t in name for t in ('NativeCollision','CollisionMesh','AuditedConvexPieces','HDR_Sphere'))
            UsdGeom.Imageable(p).CreateVisibilityAttr('invisible' if hidden else 'inherited')
    print('loaded',ncol,'colliders, frame',base,heading,'association',actors[0]['path'],actors[0]['xyz'],flush=True)
    # Resolve the historical relative reference against the lab's shared asset installation.
    text=(src/'scene.usda').read_text()
    assert text.count('../../../inter-nav-project/grutopia/assets/')==1
    text=text.replace('../../../inter-nav-project/grutopia/assets/',str(Path(os.environ['SHARE'])/'assets')+'/')
    text=text.replace('../../../inter-nav-results/',str(Path(os.environ['B'])/'inter-nav-results')+'/')
    import re
    for f in re.findall('@(.*?)@',text):assert Path(f).is_file(),f
    (dest/'source.usda').write_text(text)
    restore_original_visuals(stage,dest/'source.usda',TR/'robot_assets/g2_contact_inertia_fixed.usdc',dest/'materials.json')
    report=read(dest/'materials.json')
    print('material counts', [(k,report[k] if isinstance(report[k],int)else len(report[k]))for k in ['materials_copied','meshes_and_subsets_bound','changed_physics_materials','incorrect_visual_bindings','missing_texture_files']],flush=True)
    assert not report['changed_physics_materials']and not report['incorrect_visual_bindings']and not report['missing_texture_files']
    assert report['materials_copied']>200 and report['meshes_and_subsets_bound']>1000
    ncol2=sum(int(p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()) for p in stage.Traverse())
    assert ncol==ncol2 and ncol>200
    assert all(np.allclose(np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)),orig)for p,orig in zip(stage.GetPrimAtPath('/World/Objects').GetChildren(),reference))
    stage.GetRootLayer().Save()
    save(dest/'meta.json',dict(task=tid,gate=gate,source=sha(src/'physics_only.usdc'),visual=sha(src/'scene.usda'),
              transform=mat,actors=actors,colliders=ncol,prepared=sha(output),code=sha(Path(__file__)),material=sha(dest/'materials.json'),
              scope='Auxiliary simulation-only training render at nominal stance; not for deployment. Choice from the 24-frame nominal planner, association by nearest object for setup and scoring only. No room label passed to ACT.'))
    print('READY',tid,ncol,sha(output)[:12])
if __name__=='__main__': prepare(sys.argv[1],Path(sys.argv[2]).resolve())
