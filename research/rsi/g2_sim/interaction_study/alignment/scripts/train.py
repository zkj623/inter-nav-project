"""Leave-one-pose-out comparison and final fixed policies. No prospective pose inputs."""
from pathlib import Path
import sys, os, math
import numpy as np
from dataset import read,save,table,sha,L
from grpo import optimize, predict, design, check_derivative
SEEDS=tuple(range(201,209))
REF=[.5,.1,.1,.1,.1,.1]
ALIGN_REF=[.65,.35]
DEAD=1.0
def cost(cm):
    return .10+.01*cm
def align_action(x):
    x=np.atleast_2d(np.asarray(x,float))
    d=np.linalg.norm(x,axis=1)
    return x*np.minimum(1.,10./np.maximum(1e-6,d))[:,None]
def pay_align(locations,judgements):
    # Only a training prior for aligned grasp: separately recorded C holds within 1.5 cm.
    # Payoff draws preserve current-vs-adjust costs. The simulator checks this prior later.
    r=np.linalg.norm(locations,axis=1)
    idx=np.flatnonzero(r<1.5)
    assert len(idx)>=3
    y=np.asarray(judgements,float)
    k=60
    rewards=np.zeros((len(y),2,k))
    distance=np.linalg.norm(align_action(locations),axis=1)
    for i in range(len(y)):
        near=idx[idx!=i]
        rewards[i,0,:]=y[i]
        rewards[i,1,:]=np.resize(y[near],k)-cost(distance[i])
    return rewards
def ensemble(x,Y,prior,method,trace=None):
    return [optimize(x,Y,prior,s,method=method,trace=trace) for s in SEEDS]
def probs(W,x,prior):
    return np.stack([predict(w,x,prior) for w in W],axis=0)
def ridge(x,y,obs,penalty=2.):
    M=design(x)
    reg=penalty*np.eye(M.shape[1]); reg[0,0]=1e-6
    return design(obs)@np.linalg.solve(M.T@M+reg,M.T@y)
def supervised(x,y,obs):
    # Expected reward regression and mean in a 5-neighbor ball.
    pred=ridge(x,y,obs)
    knn=[np.mean(y[np.argsort(np.linalg.norm(x-z,axis=1))[:5]],axis=0)for z in obs]
    return pred.argmax(-1),np.asarray(knn).argmax(-1)
def check_environment():
    assert check_derivative()<1e-7
    x=np.zeros((8,2)); r=np.array([[0.,1.]]*8)
    w=optimize(x,r,[.5,.5],21)
    assert predict(w,[0.,0.],[.5,.5])[0,1]>.9
    same=optimize(x,np.ones_like(r),[.5,.5],21)
    assert np.max(abs(same))<1e-8
def comparison(d,x,y,out):
    # Each fold removes all six outcomes of the placement. C_repeat never enters training.
    n,m=y.shape
    groups={'loo':np.arange(n), 'cohort':np.array(d['cohort'])}
    scores=[];predictions=[];seed_results=[]
    for split,group in groups.items():
        methods=['frozen_c','train_best','knn5','ridge','grpo','rloo','oracle']
        choices={name:np.zeros(n,int)for name in methods}
        observed=np.zeros(n,int); seeds={k:np.zeros((len(SEEDS),n),int)for k in ('grpo','rloo')}
        for fold in np.unique(group):
            test=group==fold;train=~test
            a=x[train];b=y[train];z=x[test]
            observed[test]+=1
            choices['train_best'][test]=b.mean(0).argmax()
            choices['knn5'][test]=supervised(a,b,z)[1]
            choices['ridge'][test]=supervised(a,b,z)[0]
            for method in ('grpo','rloo'):
                W=ensemble(a,b,REF,method)
                p=probs(W,z,REF)
                choices[method][test]=p.mean(0).argmax(-1)
                seeds[method][:,test]=p.argmax(-1)
        assert (observed==1).all()
        choices['oracle']=y.argmax(1)
        for method,idx in choices.items():
            matched=y[np.arange(n),idx]; base=y[:,0]
            success=int(matched.sum()); strict=int(np.asarray(d['strict'])[np.arange(n),idx].sum())
            # Sensitivity analysis: replace only C with its independently logged repeat.
            alt=np.where(idx==0,np.array(d['C_repeat']),matched)
            s=dict(split=split,method=method,success=success,n=n,strict_and_complete=strict,
                   repeats_C_only=int(alt.sum()),change=int((idx!=0).sum()),
                   gains=int(((matched==1)&(base==0)).sum()),losses=int(((matched==0)&(base==1)).sum()))
            print(s,flush=True)
            scores.append(s)
            if method in seeds:
                for k,seed in enumerate(SEEDS):
                    aa=seeds[method][k]
                    seed_results.append(dict(split=split,method=method,seed=seed,success=int(y[np.arange(n),aa].sum()),n=n))
        for i,k in enumerate(d['ids']):
            predictions.append(dict(pose=k,split=split,cohort=d['cohort'][i],**{method:d['skills'][idx[i]]for method,idx in choices.items()}))
    table(out/'oof.csv',scores);table(out/'seed_oof.csv',seed_results);table(out/'heldout_choices.csv',predictions)
def deployable(d,x,y,out):
    aligned=pay_align(x,y[:,0]);trace=[]
    model=dict(skills=d['skills'],seeds=SEEDS,skill_ref=REF,align_ref=ALIGN_REF,dead_cm=DEAD,
               scope='fixed ACT starts; no commands to robot. Learned alignment is a pregrasp recommendation.',
               reward='complete_success - alignment*(0.1+0.01*cm), only the preparation head uses the second term',
               alignment_training='counterfactual empirical prior under 1.5cm using other historical C placements, no prospective interventions',
               optimizer=dict(outer=80,inner=3,group=16,lr=.027,clip=.2,kl=.065,l2=.006))
    for key,V,ref in [('skill',y,REF),('align',aligned,ALIGN_REF)]:
        for method in ('grpo','rloo'):
            history=[]
            weights=np.array(ensemble(x,V,ref,method,history))
            model[key+'_'+method]=weights
            trace.extend([dict(head=key,**t)for t in history])
            u=probs(weights,x,ref).mean(0)
            print('fit (not held out)',key,method,np.bincount(u.argmax(1)),flush=True)
    H=design(x); reg=2.*np.eye(H.shape[1]);reg[0,0]=1.e-6
    model['align_ridge']=np.linalg.solve(H.T@H+reg,H.T@aligned.mean(2))
    model['skill_ridge']=np.linalg.solve(H.T@H+reg,H.T@y)
    save(out/'weights.json',model);table(out/'training.csv',trace)
    print('alignment decision on grid (GRPO probabilities)')
    grid=np.array([(i,j) for i in [-5,-3,0,2,4,6,8,10] for j in [-3,0,3]])
    print(probs(model['align_grpo'],grid,ALIGN_REF).mean(0)[:,1].reshape(-1,3).round(3))
def main(out):
    check_environment()
    d=read(L/'results/data01/matrix.json')
    x=np.asarray(d['x_rgb_cm'])
    y=np.asarray(d['success'],float)
    out.mkdir(parents=True,exist_ok=False)
    deployable(d,x,y,out)
    comparison(d,x,y,out)
    save(out/'fit.json',dict(source=sha(Path(__file__)),matrix=sha(L/'results/data01/matrix.json'),model=sha(out/'weights.json'),seeds=SEEDS,n=len(y)))
if __name__=='__main__':main(Path(sys.argv[1]))
