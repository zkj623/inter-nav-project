"""One-step GRPO on logged interaction payoffs. Inputs in cm, all arrays float64.

Every training action is sampled from the previous categorical policy. There is
one context per start. No action log probability is assigned to deterministic ACT.
"""
import math
import numpy as np

def design(x):
    # Fixed physical units. No normalization estimated from held-out starts.
    x=np.atleast_2d(np.asarray(x,float))
    u=x[:,0]/5.; v=x[:,1]/3.
    return np.column_stack([np.ones_like(u),u,v,u*u,u*v,v*v])

def softmax(z):
    a=np.exp(z-z.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

def predict(W,x,ref):
    return softmax(design(x)@np.array(W)+np.log(ref))

def gradient(W,H,ref,old,actions,A,clip,kl,l2):
    """Gradient ascent on the clipped objective with exact categorical KL and L2."""
    n,g=A.shape
    p=softmax(H@W+np.log(ref))
    ratio=p/old
    I=np.arange(n)[:,None]
    r=ratio[I,actions]
    s=np.clip(r,1-clip,1+clip)
    use=(np.where(A>=0,r<=1+clip,r>=1-clip))
    weight=np.where(use,r*A,0.)/(n*g)
    summed=np.zeros_like(p)
    np.add.at(summed,(I,actions),weight)
    glogit=summed-p*summed.sum(axis=1,keepdims=True)
    logratio=np.log(p/ref)
    diverg=(p*logratio).sum(axis=1,keepdims=True)
    glogit-=kl/n*p*(logratio-diverg)
    value=np.minimum(r*A,s*A).mean()-kl*diverg.mean()-.5*l2*(W**2).sum()
    return value,H.T@glogit-l2*W

def optimize(x,payoffs,ref,seed,method='grpo',epochs=80,inner=3,group=16,
             lr=.027,clip=.20,kl=.065,l2=.006,trace=None):
    """payoffs[i,a,k]: outcomes k at placement i. Independent draws per action sample."""
    X=design(x)
    ref=np.asarray(ref,float)
    assert abs(ref.sum()-1)<1.e-10 and np.all(ref>0)
    Y=np.asarray(payoffs,float)
    if Y.ndim==2:Y=Y[:,:,None]
    n,m,k=Y.shape
    assert n==len(X) and m==len(ref) and group>1 and np.isfinite(Y).all()
    rng=np.random.default_rng(seed)
    W=np.zeros((X.shape[1],m))
    mean=W.copy()
    square=W.copy()
    i=np.arange(n)[:,None]
    steps=0
    for epoch in range(epochs):
        p=softmax(X@W+np.log(ref))
        draws=rng.random((n,group,1))
        actions=(draws>p.cumsum(axis=-1)[:,None,:-1]).sum(-1)
        scores=Y[i,actions,rng.integers(0,k,size=actions.shape)]
        std=scores.std(axis=1,keepdims=True)
        A=scores-scores.mean(axis=1,keepdims=True)
        if method=='grpo':
            A=np.divide(A,std+1e-6,out=np.zeros_like(A),where=std>1e-9)
        elif method=='rloo':
            A=A*group/(group-1)
        else:raise ValueError(method)
        for _ in range(inner):
            _,d=gradient(W,X,ref,p,actions,A,clip,kl,l2)
            steps+=1
            mean=.9*mean+.1*d
            square=.999*square+.001*d*d
            W+=lr*(mean/(1-.9**steps))/(np.sqrt(square/(1-.999**steps))+1e-8)
        if trace is not None:
            q=softmax(X@W+np.log(ref))
            trace.append(dict(seed=seed,epoch=epoch,method=method,
                              zero_std=float((std<1.e-9).mean()),reward=scores.mean(),
                              expected=(q*Y.mean(axis=2)).sum(axis=1).mean(),
                              kl=(q*np.log(q/ref)).sum(1).mean()))
    return W

def check_derivative():
    g=np.random.default_rng(531)
    H=design(g.normal(size=(5,2)))
    W=g.normal(0,.55,(6,3))
    ref=np.array([.5,.25,.25])
    args=(H,ref,np.tile(ref,(len(H),1)),g.integers(0,3,size=(5,6)),g.normal(size=(5,6)),.2,.065,.006)
    value,d=gradient(W,*args)
    num=np.zeros_like(W)
    for idx in np.ndindex(*W.shape):
        eps=np.zeros_like(W);eps[idx]=1.e-6
        num[idx]=(gradient(W+eps,*args)[0]-gradient(W-eps,*args)[0])/(2.e-6)
    assert np.max(abs(d-num))<1e-7
    return float(np.max(abs(d-num)))

if __name__=='__main__':
    print('max gradient error',check_derivative())
