import sys,json,hashlib,os
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
ROOT=Path(os.environ['G2_MODEL_ROOT']);sys.path.insert(0,str(ROOT))
from g2_kinematics import Kinematics,transform
OUT=Path(os.environ['G2_OUT']);OUT.mkdir(exist_ok=True)
scene=Path(os.environ['G2_SCENE_RUNTIME']);doc=json.loads((scene/'episodes.json').read_text());task=next(t for t in doc['tasks'] if t['id']==os.environ.get('G2_TASK_ID','S01-T09'))
# Only task start/goal enter the runner; reference path and evaluation grids are excluded.
spec={k:task[k] for k in ('id','start_position_m','start_yaw_rad','goal_position_m','goal_tolerance_m')};spec['scene']=doc['id'];center=np.round(np.asarray(spec['start_position_m'][:2])/10.)*10.;spec['map_limits']=[[float(v-15.),float(v+15.)] for v in center]
(OUT/'task.json').write_text(json.dumps(spec,indent=2))
from g2_standby_pose import load_standby,collision_footprint
k=Kinematics(ROOT/'generated/g2_crs_omnipicker.urdf');config_path=Path(os.environ.get('G2_STANDBY_CONFIG',str(Path(__file__).with_name('standby_preparation_config.json'))));qpre,pose_source=load_standby(config_path,k)
(OUT/'standby_preparation_config.json').write_bytes(config_path.read_bytes())
(OUT/'pose-source.json').write_text(json.dumps(pose_source,indent=2))
baseline=Path(os.environ['ROOT'])/'results/bkexp_n0109'
assert json.loads((baseline/'pose.json').read_text())==qpre
assert (baseline/'standby_preparation_config.json').read_bytes()==config_path.read_bytes()
assert hashlib.sha256((baseline/'robot.usdc').read_bytes()).hexdigest()=='dd25050bc7c57fc34002889dd419b43dd26a5302f2246d3a66bf121c80af6076'
stage=Usd.Stage.Open(str(baseline/'robot.usdc'));fk=k.fk(qpre,transform((*spec['start_position_m'][:2],.04),(0,0,spec['start_yaw_rad'])))
for p in stage.Traverse():
 if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in fk:UsdGeom.Xformable(p).MakeMatrixXform().Set(Gf.Matrix4d(fk[p.GetName()].T.tolist()))
assert len([p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in fk])==47
stage.GetRootLayer().Export(str(OUT/'robot.usdc'))
(OUT/'g2_collision_footprint.json').write_text(json.dumps(collision_footprint(stage,spec['start_position_m'][:2],spec['start_yaw_rad'],pose_source),indent=2))
world=Usd.Stage.CreateInMemory();world.GetRootLayer().subLayerPaths=[str(scene/'physics_only.usdc')];robot=world.DefinePrim('/robot','Xform');robot.GetReferences().AddReference(str(OUT/'robot.usdc'),'/robot');world.GetRootLayer().Export(str(OUT/'scene.usda'))
(OUT/'pose.json').write_text(json.dumps(qpre));print(spec,flush=True)
from g2_start_recovery import prepare_footprint
prepare_footprint(OUT)

