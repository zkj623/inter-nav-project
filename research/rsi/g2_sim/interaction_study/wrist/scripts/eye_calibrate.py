"""Freeze two sensor-to-render projection residuals from the source-domain camera bench only."""
from vcommon import *
D=V/'eval/pixel_calibration.csv'
d=rows(D)
subset={int(r['demo'])for r in d}
assert subset==set(range(0,64,3))and max(subset)<64
bias=[]
for j in (0,1):
    g=[r for r in d if r['geometry']=='cad'and r['region']=='both'and int(r['view'])==j]
    assert len(g)==220
    z=np.asarray([[float(r['du']),float(r['dv'])]for r in g])
    bias.append(np.median(z,axis=0))
save(V/'assets/camera_bias.json',dict(source='wb19c, stratified 22/64 training episodes, ten pre-close views per episode',training_ids=sorted(subset),
     estimator='median pixel reprojection residual of loop+rim gradient evidence at source pose',count_per_sensor=220,
     bias_px=np.array(bias),observations=sha(D),rig=sha(V/'assets/rig.npz'),rim=sha(V/'assets/rim.npz')))
print('camera biases',np.round(bias,3))
