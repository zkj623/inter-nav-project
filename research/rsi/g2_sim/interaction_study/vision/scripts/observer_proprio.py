"""Proprioception-only intervention. The image branch runs for diagnostic logging.
Its observation term is removed entirely from the action path.
State transitions and visual token centroids come from source-domain demonstrations.
"""
import torch,math
import torch.nn.functional as F
from canonical import summary,decode

class Observer:
    def __init__(self,net,seg,state,device):
        self.net=net;self.seg=seg
        self.s={k:(t.to(device)if isinstance(t,torch.Tensor)else t)for k,t in state.items()}
        self.previous=None
    def emission(self,v,q):
        v=v.flatten(1)
        # B x prototypes x camera. Distance to nearest visual training style, average over cameras.
        z=self.s
        proj=(v[:,None,:]-z['visual']).reshape(len(v),z['visual'].shape[0],3,-1)
        d=(proj**2).mean(-1).clamp(max=4.).mean(-1)
        d=d.view(len(v),-1,3).min(-1).values
        # Normalize per observation to cancel illumination offsets shared across prototypes.
        d=d-d.min(-1,keepdim=True).values
        delta=(q[:,None]-z['state'])/z['noise']
        dist=delta.square().clamp(max=16.).mean(-1)
        return -2.75*dist  # ablation: discard visual likelihood
    def update(self,e):
        if self.previous is None:
            pred=self.s['prior']
        else:pred=self.previous@self.s['transition']
        z=e+pred.clamp(min=1.e-27).log()
        self.previous=z.softmax(-1)
        return self.previous
    def rollout(self,v,q):
        return torch.stack([self.update(x)for x in self.emission(v,q)])
    @torch.no_grad()
    def __call__(self,rgb,q):
        assert len(rgb)==1
        d=self.s
        maps=summary(rgb,self.seg)
        feats=(maps-d['center'])/d['scale']
        p=self.rollout(feats,q)
        # Forecast one observation interval ahead. Issued target still uses measured qpos.
        # Transition is learned on training clips; no trajectory count enters the update.
        proposed=p@d['transition']
        z=(proposed@d['codes'])@d['basis']+d['bias']
        return decode(self.net,z.reshape(1,3,512,7,7),q,d['position']),maps
