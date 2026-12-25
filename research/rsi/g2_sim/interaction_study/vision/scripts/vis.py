"""Causal RGB-only vision modules. Never import renderer, scene annotation or trajectories."""
import torch, math
from torch import nn
import torch.nn.functional as F
import numpy as np

CAMERA_WINDOWS=((42,182),(19,204),(19,204))

def valid(device):
    z=torch.zeros(3,1,224,224,device=device)
    for i,(a,b) in enumerate(CAMERA_WINDOWS):z[i,:,a:b]=1.
    return z

def roi(device):
    # Fixed crops selected from training projections; keep original pixel coordinates.
    z=torch.zeros(3,1,224,224,device=device)
    z[0,:,79:182,37:187]=1.
    z[1,:,19:187,:205]=1.
    z[2,:,19:187,19:]=1.
    return z

class Block(nn.Module):
    def __init__(self,in_dim,out_dim,stride=1):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv2d(in_dim,out_dim,3,stride,1,bias=False),nn.GroupNorm(4,out_dim),nn.SiLU(),
            nn.Conv2d(out_dim,out_dim,3,1,1,bias=False),nn.GroupNorm(4,out_dim),nn.SiLU())
    def forward(self,x):return self.layers(x)

class Segmenter(nn.Module):
    """Predict background, basket, and robot at half resolution, no privileged information."""
    def __init__(self):
        super().__init__()
        u=torch.linspace(-1,1,112);y,x=torch.meshgrid(u,u,indexing='ij')
        self.register_buffer('coords',torch.stack([x,y]).unsqueeze(0))
        self.a=Block(11,16); self.b=Block(16,32,2);self.c=Block(32,48,2)
        self.d=Block(48,64,2);self.e=Block(64,80,2)
        self.f=Block(80+64,64); self.g=Block(64+48,48)
        self.h=Block(48+32,32);self.i=Block(32+16,16)
        self.out=nn.Conv2d(16,3,1)
    def forward(self,image,ids,windows):
        def cat(x,y):return torch.cat([F.interpolate(x,y.shape[-2:],mode='bilinear',align_corners=False),y],1)
        v=F.avg_pool2d(windows,2)
        x=F.avg_pool2d(image,2)
        z=torch.log(x+.006)
        n=v.sum((2,3),keepdim=True)
        centered=(z-(z*v).sum((2,3),keepdim=True)/n)*v
        normalized=centered/torch.sqrt((centered.square().sum((2,3),keepdim=True)/n)+.006)
        encoding=(ids[:,None]==torch.arange(3,device=x.device)).float()[:,:,None,None].expand(-1,-1,112,112)
        data=torch.cat([x,normalized.clamp(-4.,4.),self.coords.expand(len(x),-1,-1,-1),encoding],1)
        a=self.a(data);b=self.b(a);c=self.c(b);d=self.d(c);e=self.e(d)
        f=self.f(cat(e,d));g=self.g(cat(f,c));h=self.h(cat(g,b));i=self.i(cat(h,a))
        return self.out(i)

def randomize(x,mask,windows,strength=1.,background=True):
    """Darkening, light fields, color shifts, blur, structured background and sensor noise.
    Inputs N x 3 x 224 x 224. mask is training-only or a predicted foreground.
    """
    n=x.shape[0];dev=x.device
    def rand(ch=1,a=1):return torch.rand((n,ch,a,a),device=dev)
    def interp(t):return F.interpolate(t,(224,224),mode='bilinear',align_corners=False)
    v=x
    if background:
        w=interp((mask[:,None]>0).float())
        w=F.avg_pool2d(w,5,1,2).clamp(0,1)
        # Perturbed textures and random colors, no scenes from the test set.
        field=interp(rand(3,6))
        tex=interp(rand(1,15))
        swap=(x.roll(1,0).flip((2,))+field)*.5
        source=torch.where(rand()<.45,swap,(.7*field+.3*tex))
        a=rand()*.88*(rand()<.8)
        v=x+(1-w)*a*(source-x)
    # Includes the very dark regime. Avoid conditioning on the room identity.
    light=interp(rand(1,4))
    tint=.70+rand(3)*.63
    exposure=torch.exp(-4.65*rand()+.57)
    gamma=.55+rand()*1.5
    mixed=(v.clamp(.001,1.)**gamma)*tint*exposure*(.5+light)
    gray=mixed.mean(1,keepdim=True)
    mixed=gray+(mixed-gray)*(.1+rand()*1.5)
    mixed=mixed+rand(3)*rand()*.025
    mixed=mixed+torch.randn_like(x)*(.002+rand()*.016)
    mixed=torch.where(rand()<.18,F.avg_pool2d(mixed,3,1,1),mixed)
    mixed=(mixed.clamp(0,1)*255.).round()/255.
    return (x+strength*(mixed-x))*windows

def masks(segmenter,images,ids,windows):
    prob=segmenter(images,ids,windows).float().softmax(1)
    fg=(1-prob[:,:1])
    # Include a narrow contact margin and do not move image coordinates.
    keep=F.max_pool2d(fg,5,1,2)
    keep=F.interpolate(keep,(224,224),mode='bilinear',align_corners=False)
    return keep*windows,prob

def crop_or_segment(images,method,ids,windows,segmenter=None):
    if method=='full':return images,None
    if method=='local':gate,probs=roi(images.device)[ids],None
    elif method in ('seg','joint'):
        gate,probs=masks(segmenter,images,ids,windows)
        if method=='joint':gate=gate*roi(images.device)[ids]
    else:raise ValueError(method)
    # Constant fill is computed without evaluation examples. Keep letterbox padding black.
    out=(images*gate+.50*(1-gate))*windows
    return out,probs
