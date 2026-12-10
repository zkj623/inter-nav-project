"""Regression checks for the two dangerous scaling errors: unit conversion and object size."""
import hashlib, tempfile, unittest
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Gf
import numpy as np
from scale_multiobject import set_stage

class ScalingContract(unittest.TestCase):
    def source(self, path, scale=.01, object_scale=False):
        stage=Usd.Stage.CreateNew(str(path))
        UsdGeom.Xform.Define(stage,'/World')
        UsdGeom.Xform.Define(stage,'/World/Environment').AddScaleOp().Set(Gf.Vec3f(scale))
        xf=UsdGeom.Xform.Define(stage,'/World/Objects/O01')
        xf.AddTranslateOp(opSuffix='benchmark').Set(Gf.Vec3d(2,3,.015))
        if object_scale:xf.AddScaleOp().Set(Gf.Vec3f(1.2))
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.)
        UsdGeom.Cube.Define(stage,'/World/Objects/O01/Body').CreateSizeAttr(.3)
        stage.GetRootLayer().Save()
    def objects(self):return [{'instance_id':'O01','position_m':[2.4,3.6,.015],'parking_position_m':[4.8,6,.015]}]
    def test_source_preserved_and_metric_object_not_scaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'source.usda';out=Path(tmp)/'scaled.usda';self.source(src)
            digest=hashlib.sha256(src.read_bytes()).hexdigest()
            set_stage(src,out,self.objects(),False)
            self.assertEqual(digest,hashlib.sha256(src.read_bytes()).hexdigest())
            s=Usd.Stage.Open(str(out));c=UsdGeom.XformCache()
            body=s.GetPrimAtPath('/World/Objects/O01/Body')
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeWorldBound(body).ComputeAlignedRange()
            self.assertTrue(np.allclose(box.GetSize(),[.3,.3,.3]))
            self.assertTrue(np.allclose(c.GetLocalToWorldTransform(body).ExtractTranslation(),[2.4,3.6,.015]))
            self.assertAlmostEqual(s.GetPrimAtPath('/World/Objects/O01').GetAttribute('physics:mass').Get(),1.)
            self.assertTrue(np.allclose(s.GetPrimAtPath('/World/Environment').GetAttribute('xformOp:scale').Get(),[.012]*3))
    def test_reject_missing_centimetre_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'source.usda';self.source(src,scale=1.)
            with self.assertRaises(ValueError):set_stage(src,Path(tmp)/'bad.usda',self.objects(),False)
    def test_reject_scaled_interaction_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'source.usda';self.source(src,object_scale=True)
            with self.assertRaises(ValueError):set_stage(src,Path(tmp)/'bad.usda',self.objects(),False)

if __name__=='__main__':unittest.main()
