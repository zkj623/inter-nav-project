"""Exploratory effect of group size and reference policy on logged skill choice. No winner selection."""
from dataset import *
from train import SEEDS,REF
from grpo import optimize,predict,design,softmax

def analytic(x,y,ref):
    # Complete reward matrix permits an exact expectation. Same features and regularizers, 240 Adam steps.
    h=design(x);w=np.zeros((h.shape[1],y.shape[1]))
    m=np.zeros_like(w);v=np.zeros_like(w)
    for t in range(1,241):
        p=softmax(h@w+np.log(ref))
        delta=y-.065*np.log(p/ref)
        grad=h.T@(p*(delta-(delta*p).sum(1,keepdims=True)))/len(h)-.006*w
        m=.9*m+.1*grad;v=.999*v+.001*grad*grad
        w+=.027*m/(1.-.9**t)/(np.sqrt(v/(1.-.999**t))+1e-8)
    return w
def experiment(out):
    dat=read(L/'results/data01/matrix.json')
    x=np.array(dat['x_rgb_cm']); y=np.array(dat['success'],float)
    n=len(y);totals=[];seeds=[];rows=[];out.mkdir()
    for variant,g,ref in [('grpo_4',4,REF),('grpo_8',8,REF),('grpo_16',16,REF),('grpo_32',32,REF),
                          ('grpo_uniform_16',16,np.ones(6)/6),('expected',0,REF)]:
        for split,key in [('loo',np.arange(n)),('cohort',np.array(dat['cohort']))]:
            scores=np.zeros((len(SEEDS),n,y.shape[1]));early=[];late=[]
            for fold in np.unique(key):
                test=key==fold;train=~test
                X=x[train];Y=y[train]
                if g==0:
                    w=analytic(X,Y,ref)
                    scores[:,test]=predict(w,x[test],ref)
                else:
                    for i,seed in enumerate(SEEDS):
                        trace=[]
                        w=optimize(X,Y,ref,seed,group=g,trace=trace)
                        early.append(trace[0]['zero_std']);late.append(trace[-1]['zero_std'])
                        scores[i,test]=predict(w,x[test],ref)
            a=scores.mean(0).argmax(axis=1)
            gains=y[np.arange(n),a]-y[:,0]
            individual=[int(y[np.arange(n),z.argmax(1)].sum()) for z in scores]
            entry=dict(method=variant,split=split,correct=int(gains.sum()+y[:,0].sum()),n=n,wins=int(sum(gains>0)),
                       losses=int(sum(gains<0)),minimum=min(individual),maximum=max(individual),mean=np.mean(individual),
                       zero_early=np.mean(early) if early else None,zero_late=np.mean(late)if late else None)
            totals.append(entry)
            for k,z in enumerate(individual):
                if g or k==0:seeds.append(dict(method=variant,split=split,seed=SEEDS[k]if g else None,complete=z,n=n))
            rows.extend(dict(method=variant,split=split,pose=dat['ids'][i],index=int(q),skill=dat['skills'][q],hit=int(y[i,q]))for i,q in enumerate(a))
            print(variant,split,entry['correct'],entry['wins'],entry['losses'],entry['minimum'],entry['maximum'],flush=True)
    table(out/'ablation.csv',totals);table(out/'ablation_seeds.csv',seeds);table(out/'choices.csv',rows)
if __name__=='__main__':
    import sys
    experiment(Path(sys.argv[1]))
