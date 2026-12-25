"""One light-only ablation. Same initial condition, thresholds, room and ACT weight.
Use the inspection lights of the upstream planning capture at the fixed home camera.
"""
from pathlib import Path
import ast,hashlib,json,time
D=Path(__file__).resolve().parent
def sha(name):return hashlib.sha256((D/name).read_bytes()).hexdigest()
def put(name,s):
 ast.parse(s)
 with (D/name).open('x')as f:f.write(s)
control='room_runner3.py'
s=(D/control).read_text()
needle="    prepared=OUT/'prepared_scene.usdc'"
assert s.count(needle)==1
lighting="""    # Diagnostic condition only: illumination changes, never write poses to the object.
    from pxr import UsdLux
    ambient=UsdLux.DomeLight.Define(stage,'/World/InspectionAmbient')
    ambient.CreateIntensityAttr(1600.)
    lamp=UsdLux.SphereLight.Define(stage,'/World/InspectionSpot')
    lamp.CreateIntensityAttr(1800.);lamp.CreateRadiusAttr(.22)
    UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(.49352,.02375,1.55076))
    result['light_diagnostic']=dict(dome=1600,sphere=1800,radius_m=.22,xyz=[.49352,.02375,1.55076],note='copied inspection light intensities; cannot claim natural light performance')
"""
put('room_light.py',s.replace(needle,lighting+needle))
s=(D/'room_episode3.py').read_text().replace(sha(control),sha('room_light.py')).replace(control,'room_light.py').replace('room_episode3.py','light_episode.py')
put('light_episode.py',s)
s=(D/'room_batch3.py').read_text().replace(control,'room_light.py').replace('room_episode3.py','light_episode.py')
put('light_batch.py',s)
p=D.parent/'reports/illumination_design.json'
with p.open('x')as f:
 json.dump(dict(control=sha(control),intervention=sha('room_light.py'),time=time.time(),
   change='ambient and sphere setup from earlier bk_probe; no policy change',
   reason='first S01 mean 5/255 vs 134/255 in fixed-base training domain; fixed threshold lacks support and rank extrapolation invalid.',
   scope='one exploratory matched comparison, full ACT hold protocol plus external contacts'),f,indent=2)
print('lighting delta pinned',sha(control)[:10],sha('room_light.py')[:10])
