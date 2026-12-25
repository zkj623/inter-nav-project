"""CPU inference demo for the exported ACT policy. No robot interface."""
import argparse,os,json,hashlib
from pathlib import Path
import numpy as np
import torch
def sha(f):
    with open(f,'rb')as stream:
        v=hashlib.sha256()
        for b in iter(lambda:stream.read(2**20),b''):v.update(b)
    return v.hexdigest()
class VisualACT:
    def __init__(self,folder):
        here=Path(folder)
        spec=json.loads((here/'export.json').read_text())
        if sha(here/'actor.pt')!=spec['policy']or sha(here/'initial.npy')!=spec['prior']:
            raise ValueError('unrecognized model or prior')
        self.model=torch.jit.load(str(here/'actor.pt'),map_location='cpu').eval()
        self.initial=torch.from_numpy(np.load(here/'initial.npy',allow_pickle=False))
        self.reset()
    def reset(self):
        self.state=self.initial.clone()
    @torch.inference_mode()
    def predict(self,rgb,qpos):
        if rgb.dtype!=np.uint8 or rgb.shape!=(3,224,224,3):raise ValueError('RGB must be uint8 [3,224,224,3]')
        if qpos.shape!=(16,) or not np.isfinite(qpos).all():raise ValueError('expected 16 measured joint angles in radians')
        pred,self.state,control_mask=self.model(torch.as_tensor(rgb),torch.as_tensor(qpos,dtype=torch.float32),self.state)
        if not torch.isfinite(pred).all() or abs(float(self.state.sum())-1.)>.0001: raise ValueError('nonfinite or invalid posterior')
        return pred.numpy(),control_mask.numpy()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--freeze',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(4)
    actor=VisualACT(opt.folder)
    clip=np.load(opt.folder/'sensor_clip.npz',allow_pickle=False)
    x=clip['rgb'];joints=clip['qpos']
    values=[]
    for i,q in enumerate(joints):
        chunk,mask=actor.predict(x[0]if opt.freeze else x[i],q)
        if chunk.shape!=(50,16):raise ValueError('output schema')
        values.append(chunk[:10])
    a=np.stack(values)
    print('queries',len(values),'chunk shape',chunk.shape,'frozen frame',opt.freeze)
    print('mean absolute target (rad)',round(float(np.abs(a).mean()),6))
    print('diagnostic inference only. No actuation.')
