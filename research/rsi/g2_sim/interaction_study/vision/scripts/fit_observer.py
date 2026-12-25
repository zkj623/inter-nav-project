"""Fit a hidden Markov visual adapter from non-evaluation data, using 96 ordered states."""
from vcommon import *
import torch
from scipy.spatial.distance import cdist
from observer import Observer
D=V/'assets/canonical'
def read_t(s):return torch.load(D/(s+'.pt'),map_location='cpu',weights_only=True)
def match(q,prototype):
    # Order-constrained assignment of source demonstrations, offline only.
    dist=cdist(q,prototype,metric='sqeuclidean')/q.shape[-1]
    n,m=dist.shape;score=np.full((n+1,m+1),1.e7);score[0,0]=0
    pre=np.zeros((n,m),int)
    for i in range(n):
        for j in range(m):
            choices=[score[i,j+1]+.001,score[i,j],score[i,j-1]+.001 if j else 1.e7]
            h=int(np.argmin(choices))
            score[i+1,j+1]=choices[h]+dist[i,j];pre[i,j]=h
    a=[];j=m-1
    for i in reversed(range(n)):
        a.append(j);j-=pre[i,j]
    a=np.array(a[::-1])
    assert a.min()>=0 and a.max()<m
    return a
def smooth(labels,values,m):
    d=np.abs(np.arange(m)[None,:]-labels[:,None])
    mat=np.exp(-.5*(d/.70)**2)
    mat=(mat/mat.sum(0)).T
    return torch.tensor(mat,dtype=torch.float)@values.reshape(len(labels),-1)
def train():
    torch.manual_seed(612)
    torch.set_num_threads(4)
    dest=V/'models/observer';dest.mkdir()
    d=torch.load(V/'models/latent/encoder.pt',map_location='cpu',weights_only=True)
    state={k:d[k]for k in ('basis','bias','center','scale','position')}
    names=['nominal']+['u%02d'%i for i in range(3,13)]
    frames=[read_t(x)for x in names]
    q=torch.stack([f['state']for f in frames])
    cue=torch.stack([((f['inputs']-d['center'])/d['scale']) for f in frames])
    z=torch.stack([(f['tokens'].float()-d['bias'])@d['basis'].T for f in frames])
    # Knots based on the observed motion arc and camera feature changes. Stationary portions have fewer knots.
    a=q[0,1:]-q[0,:-1]
    b=(cue[0,1:,0]-cue[0,:-1,0]).flatten(1)
    speed=(.07+a.square().mean(1).sqrt().clip(max=.3)+.2*b.square().mean(1).sqrt()).numpy()
    curve=np.r_[0,speed.cumsum()]
    m=96
    label=np.rint(curve/curve[-1]*(m-1)).astype(int)
    centers=smooth(label,q[0],m)
    for _ in range(2):
        tags=[match(row.numpy(),centers.numpy())for row in q]
        centers=smooth(np.concatenate(tags),q.flatten(0,1),m)
    idx=np.concatenate(tags)
    codes=smooth(idx,z.flatten(0,1),m)
    visual=smooth(idx,cue[:,:,0].flatten(0,1),m)
    stack=[visual]
    for key in ['s02','s06']:
        aux=read_t(key)
        stack.append(smooth(tags[0],(aux['inputs'][:,0]-d['center'])/d['scale'],m))
    state['visual']=torch.stack(stack,dim=1).flatten(0,1)
    initial=np.zeros(m)
    transition=np.zeros((m,m))
    for seq in tags:
        initial[seq[0]]+=1;np.add.at(transition,(seq[:-1],seq[1:]),1.)
    for i in range(m):
        transition[i,i]+=.8
        transition[i,min(m-1,i+1)]+=1.
        transition[i,min(m-1,i+2)]+=.2
    transition[-1,-1]+=30
    trans=transition/transition.sum(1,keepdims=True)
    residual=q.flatten(0,1)-centers[idx]
    floor=torch.tensor([.115]*14+[.25]*2)
    noise=torch.maximum(floor,1.5*residual.std(0))
    state.update(prior=torch.tensor(initial/initial.sum(),dtype=torch.float),
        transition=torch.tensor(trans,dtype=torch.float),state=centers,noise=noise,codes=codes)
    results=[]
    for key in ['u01','u02','s02','s06']:
        c=read_t(key);x=(c['inputs'][:,0]-d['center'])/d['scale']
        tgt=match(c['state'].numpy(),centers.numpy())
        for kind,y in [('live',x),('freeze',x[:1].expand_as(x))]:
            post=Observer(None,None,state,'cpu').rollout(y,c['state'])
            path=(post@torch.arange(m,dtype=torch.float)).numpy()
            results.append(dict(clip=key,trace=kind,median_bin_error=float(np.median(abs(path-tgt))),end=float(path[-1])))
            print(key,kind,np.round(path[::16],1),results[-1]['median_bin_error'],flush=True)
    assert set(state)==set(['basis','bias','position','scale','center','visual','state','transition','prior','noise','codes'])
    torch.save(state,dest/'encoder.pt')
    save(dest/'validation.json',dict(learned_on=names+['s02','s06'],holdout=['u01','u02'],reports=results))
    cfg=dict(kind='observer',variant='canonical',base=cksha,adapter='models/observer/encoder.pt',segmenter='models/seg01/seg3200.pt',
        dependencies=['models/observer/encoder.pt','models/seg01/seg3200.pt','scripts/canonical.py','scripts/observer.py','scripts/policy_observer.py'])
    save(V/'models/observer.json',cfg)
if __name__=='__main__':train()
