"""CPU-only ACT + visual offset adapter, simulation research only.
The ACT CPU folder must be next to this folder, or passed as a parameter.
"""
import numpy as np
import torch
import sys,json,hashlib
from pathlib import Path
from position_feedback import Position
from vis import Segmenter,valid
class RegisteredACT:
    def __init__(self,bundle=None,actor_root=None):
        root=Path(bundle) if bundle else Path(__file__).resolve().parent
        actor_root=Path(actor_root)if actor_root else root.parent/'Genie02-ACT-CPU'
        sys.path.insert(0,str(actor_root))
        from demo_actor import VisualACT
        self.act=VisualACT(actor_root)
        self.offset=Position(root/'policies')
        state_path=root/'policies/seg3200.pt'
        sig='33af2ff699a162cdb681b3da827400b0ef16b449a9236104ac28d7f6bdb3a12b'
        if hashlib.sha256(state_path.read_bytes()).hexdigest()!=sig:raise ValueError('unexpected segmenter')
        self.s=Segmenter()
        self.s.load_state_dict(torch.load(state_path,map_location='cpu',weights_only=True)['model']);self.s.eval()
        self.reset()
    def reset(self):
        self.act.reset()
        self.offset.reset()
    @torch.inference_mode()
    def predict(self,images,qpos):
        if images.shape!=(3,224,224,3) or images.dtype!=np.uint8:raise ValueError('3 RGB uint8 views at 224x224 required')
        if qpos.shape!=(16,)or not np.isfinite(qpos).all():raise ValueError('16 measured joint angles required')
        q=self.offset.correct_state(np.asarray(qpos,dtype='f8'))
        if self.offset.seeing(q):
            x=torch.from_numpy(images[:1]).permute(0,3,1,2).float()/255.
            p=self.s(x,torch.zeros(1,dtype=torch.long),valid('cpu')[:1]).float().softmax(1)
            self.offset.observe(images[0],p[0,1].numpy())
        block,_=self.act.predict(images,q)
        return self.offset.command(block.astype('f8'))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',type=Path,default=Path(__file__).resolve().parent.parent/'Genie02-ACT-CPU')
    p.add_argument('--clip',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    actor=RegisteredACT(actor_root=args.cpu)
    data=np.load(args.clip or args.cpu/'sensor_clip.npz',allow_pickle=False)
    x=data['rgb'];q=data['qpos']
    if len(x)!=len(q) or not len(x):raise ValueError('empty or unsynchronized clip')
    cmd=[]
    for i in range(len(x)):
        a,d=actor.predict(x[i],q[i])
        cmd.append(a[:10])
    print('ACT sensor queries',len(x),'final estimate mm',np.round(d['estimate_mm'],2),'residual mm',np.round(d['residual_mm'],2))
    print('command RMS (rad)',np.round(np.mean(np.stack(cmd)**2)**.5,6))
    print('Replay of logged sensor inputs only. No physical actuation.')
