"""Causal recurrent visual adapter. A call consumes one observation and a recurrent state.
No step count, reference bank, stored video or hand-coded arm targets are used at inference.
"""
from canonical import summary,decode
import torch
from torch import nn
import torch.nn.functional as F

class VisualMemory(nn.Module):
    def __init__(self,rank=48):
        super().__init__()
        self.visual=nn.Sequential(nn.Linear(3*3*14*14,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,80),nn.LayerNorm(80))
        self.joints=nn.Sequential(nn.Linear(16,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.LayerNorm(48))
        self.gru=nn.GRU(128,160,1,batch_first=True)
        self.out=nn.Sequential(nn.Linear(160,192),nn.SiLU(),nn.Linear(192,rank))
    def forward(self,x,q,hidden=None):
        v=self.visual(x.flatten(2));j=self.joints(q)
        h,hidden=self.gru(torch.cat([v,j],dim=-1),hidden)
        return self.out(h),hidden
class RecurrentPolicy:
    def __init__(self,net,segmenter,state,device):
        self.net=net
        self.seg=segmenter
        self.state=state
        self.encoder=VisualMemory(state['basis'].shape[0]).to(device)
        self.encoder.load_state_dict(state['encoder'],strict=True);self.encoder.eval()
        self.hidden=None
        for name in ('basis','bias','position','center','scale','vstd'):
            self.state[name]=self.state[name].to(device)
    @torch.no_grad()
    def __call__(self,rgb,q):
        assert len(q)==len(rgb)==1
        t=self.state
        maps=summary(rgb,self.seg)
        u=(maps-t['center'])/t['scale']
        a,self.hidden=self.encoder(u[None],q[None],self.hidden)
        tokens=((a[0]*t['vstd'])@t['basis']+t['bias']).reshape(1,3,512,7,7)
        return decode(self.net,tokens,q,t['position']),maps
