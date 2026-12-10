"""Regression checks for adjusted USD/episode consistency and cached audits."""
import hashlib,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from pxr import Usd,Sdf,Gf

class AdjustedAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'source';self.out=self.root/'adjusted'
        for p in (self.source,self.out):(p/'S01').mkdir(parents=True)
        obj={'instance_id':'O01','asset_id':'fixture','dimensions_m':[.2,.2,.3],'mass_kg':1.,'static_friction':1.,'dynamic_friction':.9,'yaw_deg':0.,'position_m':[1.,1.,.015],'parking_position_m':[2.,2.,.015]}
        task={'id':'S01-T01','class':'interaction_required','start_position_m':[0.,0.,0.],'goal_position_m':[1.,0.,0.],'start_yaw_rad':0.,'reference_route_xy_m':[[0.,0.],[1.,0.]],'cleared_route_length_m':1.,'scaled_geometry_passed':True}
        original={'id':'S01','objects':[obj],'tasks':[task]}
        (self.source/'S01/episodes.json').write_text(json.dumps(original))
        changed=json.loads(json.dumps(original));changed['objects'][0].update(position_m=[3.,1.,.015],parking_position_m=[4.,2.,.015],yaw_deg=90.)
        (self.out/'S01/episodes.json').write_text(json.dumps(changed))
        for name,parked in [('scene.usda',False),('physics_only.usdc',False),('cleared_scene.usda',True),('physics_parked.usdc',True)]:
            stage=Usd.Stage.CreateInMemory();env=stage.DefinePrim('/World/Environment','Xform')
            env.CreateAttribute('xformOp:scale',Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(.01))
            prim=stage.DefinePrim('/World/Objects/O01','Xform');field='parking_position_m' if parked else 'position_m'
            prim.CreateAttribute('xformOp:translate:benchmark',Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*obj[field]))
            prim.CreateAttribute('xformOp:rotateZ:benchmark',Sdf.ValueTypeNames.Float).Set(0.)
            prim.CreateAttribute('physics:mass',Sdf.ValueTypeNames.Float).Set(1.)
            stage.GetRootLayer().Export(str(self.source/'S01'/name))
            env.GetAttribute('xformOp:scale').Set(Gf.Vec3f(.012));prim.GetAttribute('xformOp:translate:benchmark').Set(Gf.Vec3d(*changed['objects'][0][field]));prim.GetAttribute('xformOp:rotateZ:benchmark').Set(90.)
            stage.GetRootLayer().Export(str(self.out/'S01'/name))
        snapshot={'root':str(self.source),'files':{str(p.relative_to(self.source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.source.rglob('*') if p.is_file()}}
        for name in ('source_snapshot.json','scaled_source_snapshot.json'):(self.out/name).write_text(json.dumps(snapshot))

    def audit(self):
        return subprocess.run([sys.executable,str(Path(__file__).with_name('freeze_adjusted_revision.py')),'--out',str(self.out),'--evaluator','unused','--audit-only'],capture_output=True,text=True)

    def test_adjusted_xy_and_yaw_allowed(self):
        result=self.audit();self.assertEqual(result.returncode,0,result.stderr)

    def test_cached_audit_rechecks_changed_episode_pose(self):
        self.assertEqual(self.audit().returncode,0)
        path=self.out/'S01/episodes.json';d=json.loads(path.read_text());d['objects'][0]['position_m'][0]+=1;path.write_text(json.dumps(d))
        self.assertNotEqual(self.audit().returncode,0)

    def test_physics_attribute_change_rejected(self):
        path=self.out/'S01/physics_only.usdc';stage=Usd.Stage.Open(str(path));stage.GetPrimAtPath('/World/Objects/O01').GetAttribute('physics:mass').Set(2.);stage.GetRootLayer().Save()
        self.assertNotEqual(self.audit().returncode,0)

if __name__=='__main__':unittest.main()
