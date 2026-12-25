"""Materialize a separate local ACT server with fixed first-frame calibration."""
from pathlib import Path
from dataset import sha,save,read,L,C
import ast,time
D=L/'scripts'
def write(f,code,py=True):
    if py:ast.parse(code)
    with f.open('x')as t:t.write(code)
target=L/'results/act_camera/train_reference.json'
assert read(target)['n']==64
server=L/'env/act_safe_load.py'
s=server.read_text()
assert s==(C/'act/woven/act_policy_server.py').read_text().replace('weights_only=False','weights_only=True')
needle="from g2_act_model import make_model,normalize_images"
body=needle+"""
import os,sys
lab=Path(os.environ['LAB'])
sys.path.insert(0,str(lab/'scripts'))
from photo_adapt import Calibrator
preprocess=Calibrator(lab/'results/act_camera/train_reference.json','SHA_HERE',lab/'results'/os.environ['G2_JOB']/'camera_lut.json')
""".replace('SHA_HERE',sha(target))
s=s.replace(needle,body)
needle=".reshape(3,224,224,3).copy();asset=request['asset'];"
assert s.count(needle)==1
s=s.replace(needle,".reshape(3,224,224,3).copy();images=preprocess(images);asset=request['asset'];")
out=L/'env/act_photometric.py'
write(out,s)
shell=D/'disk.sh'
s=shell.read_text().replace('env/act_safe_load.py','env/act_photometric.py')
write(D/'photo_disk.sh',s,False)
ep=(D/'light_episode.py').read_text()
needle="(X/'act_policy_server.py').read_text()==(C/'act/woven/act_policy_server.py').read_text().replace('weights_only=False','weights_only=True')"
assert ep.count(needle)==1
ep=ep.replace(needle,f"sha(X/'act_policy_server.py')=='{sha(out)}' and sha(L/'scripts/photo_adapt.py')=='{sha(D/'photo_adapt.py')}'").replace('light_episode.py','calibrated_episode.py')
write(D/'calibrated_episode.py',ep)
batch=(D/'light_batch.py').read_text().replace('light_episode.py','calibrated_episode.py').replace('scripts/disk.sh','scripts/photo_disk.sh')
write(D/'calibrated_batch.py',batch)
save(L/'reports/photometric_design.json',dict(stage='exploratory, post hoc image-shift diagnosis',time=time.time(),reference=sha(target),
     script=sha(D/'photo_adapt.py'),server=sha(out),controller=sha(D/'room_light.py'),condition='Identical lit scene trajectory policy, 9 monotone LUTs per episode, estimated at t=0 before any action; no future observations or rewards used for LUT.'))
print('pinned',sha(target),sha(out))
