"""Snapshot once-only estimates and closed-loop pre-closure servo. Visual weights are identical."""
from setup_study import *
source=V/'adjust/scripts/serve_track_batched.py'
code=source.read_text()
assert code.count('from cross_policy_batched import Controller')==1
code=code.replace('from cross_policy_batched import Controller','from policy_wrist import Controller')
server=V/'env/serve_wrist.py'
ast.parse(code)
if not server.exists():server.write_text(code)
assert server.read_text()==code
extra=['scripts/'+k+'.py'for k in ['rim_common','rim_edges','binocular','wrist_servo','policy_wrist']]
extra+=['assets/'+k for k in ['rig.npz','arms.json','rim.npz','mask_open.npy','camera_bias.json','raster.so']]
assert sha(V/'assets/rim.npz')==read(V/'assets/camera_bias.json')['rim']
for f in extra:
    if f.endswith('.py'):ast.parse((V/f).read_bytes())
for k in ('once','servo'):
    bind(k,'track_correct','env/serve_wrist.py',extra,
         dict(wrist=k,observations_min=4,pose='fixed calibrated cameras, upright basket on floor',primary='strict',
              limit_mm=14.,change_mm=2.4,cutoff_grip_rad=-.72,cutoff_height=.439))
