"""Learned camera front end for the original frozen ACT decoder.
The only per-step inputs are current RGB, joint angles, and the asset class.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from vis import Segmenter,valid,roi

def summary(rgb,seg):
    b=len(rgb)
    x=rgb.flatten(0,1)
    ids=torch.arange(3,device=x.device).repeat(b)
    w=valid(x.device)[ids]
    prob=seg(x,ids,w).float().softmax(1)
    fg=1.-prob[:,:1]
    gray=torch.log1p(255*x.mean(1,keepdim=True))
    u=gray-F.avg_pool2d(gray,15,1,7)
    u=F.avg_pool2d(u,2)
    u=u/(u.square().mean((2,3),keepdim=True)+.001).sqrt()
    roi_mask=F.avg_pool2d(roi(x.device)[ids]*w,2)
    z=torch.cat([prob[:,1:],u.clamp(-3.,3.)*fg],1)*roi_mask
    pooled=F.avg_pool2d(z,8).reshape(b,3,3,14,14)
    return pooled

class AdaptEncoder(nn.Module):
    def __init__(self,rank,joint=True):
        super().__init__()
        self.with_state=joint
        self.image=nn.Sequential(nn.Linear(3*3*14*14,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,96),nn.LayerNorm(96))
        if joint:self.state=nn.Sequential(nn.Linear(16,128),nn.SiLU(),nn.Linear(128,96),nn.LayerNorm(96))
        self.project=nn.Sequential(nn.Linear(192 if joint else 96,256),nn.SiLU(),nn.Linear(256,192),nn.SiLU(),nn.Linear(192,rank))
    def forward(self,views,q):
        v=self.image(views.flatten(1))
        if self.with_state:v=torch.cat((v,self.state(q)),dim=-1)
        return self.project(v)

def decode(net,Fmap,q,postoken):
    # Same inference as DETRVAE.forward with a learned visual adapter before the transformer.
    z=net.latent_out_proj(torch.zeros((len(q),net.latent_dim),device=q.device))
    goal=net.task_embedding(torch.zeros(len(q),dtype=torch.long,device=q.device))
    robot=net.input_proj_robot_state(q)+goal
    feat=torch.cat(Fmap.unbind(1),dim=3)
    pos=torch.cat([postoken]*3,dim=3)
    hs=net.transformer(feat,None,net.query_embed.weight,pos,z,robot,net.additional_pos_embed.weight)[0]
    return net.action_head(hs)
def real_tokens(net,normalize,im):
    feats=[]
    for ch in range(3):
        ft,p=net.backbones[0](normalize(im)[:,ch])
        feats.append(net.input_proj(ft[0]))
    return torch.stack(feats,1),p[0][:1]

class CanonicalPolicy:
    def __init__(self,net,segmenter,state,device):
        self.net=net
        self.seg=segmenter
        self.state=state
        self.encoder=AdaptEncoder(state['basis'].shape[0],state['joint']).to(device)
        self.encoder.load_state_dict(state['encoder'],strict=True)
        self.encoder.eval()
        self.device=device
        for name in ('basis','bias','position','center','scale','vstd'):
            self.state[name]=self.state[name].to(device)
    @torch.no_grad()
    def __call__(self,rgb,q):
        t=self.state
        maps=summary(rgb,self.seg)
        u=(maps-t['center'])/t['scale']
        a=self.encoder(u,q)
        tokens=((a*t['vstd'])@t['basis']+t['bias']).reshape(len(q),3,512,7,7)
        return decode(self.net,tokens,q,t['position']),maps
