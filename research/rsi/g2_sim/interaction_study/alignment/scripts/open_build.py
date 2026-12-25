from pathlib import Path
import hashlib,os,json,ast
import numpy as np,h5py
from dataset import read,save,sha,L
R=L/'results'
D=L/'scripts'
src=R/'station_nominal_90_v1'
base=read(src/'summary.json')
assert base['complete_success']and base['harness_success']and base['strict_3s_hold']
t=src/'trials'/base['trial']/'episode.partial.hdf5'
with h5py.File(t,'r')as f:
 a=f['action'][:]
 assert a.shape==(1600,16)and np.isfinite(a).all()
z=R/'reference_action';z.mkdir()
np.save(z/'absolute.npy',a,allow_pickle=False)
save(z/'provenance.json',dict(reference=base['job'],file=sha(t),actions=sha(z/'absolute.npy'),n=1600,policy=base['sha256']))
s=(D/'room_runner3.py').read_text()
from transfer_text import as_open_loop
s=as_open_loop(s)
ast.parse(s)
with (D/'open_runner.py').open('x')as f:f.write(s)
s=(D/'score.py').read_text().replace("meta=d.get('policy_evaluation')","meta=d.get('open_loop_evaluation')")
s=s.replace("assert meta.get('sha256')==cksha and meta.get('inference_calls'),'missing model identity or inference'","assert meta['reference_sha256']==cksha and meta['inference_calls']==0")
s=s.replace("policy_calls=len(meta['inference_calls'])","policy_calls=0,executed=meta['frames']")
s=s.replace("result['policy_calls']<round(c['duration']*2)", "result['executed']<round(c['duration']*20)")
assert "result['policy_calls']"not in s
ast.parse(s)
if (D/'score_open.py').exists():
    assert (D/'score_open.py').read_text() == s
else:
    with (D/'score_open.py').open('x') as f:
        f.write(s)
print('reference ready',sha(z/'absolute.npy'))
