"""Secondary, exploratory offline evaluation. Frozen prospective predictions are never changed.
The two-arm observed table replaces the proxy alignment reward in training. Each fold omits
both arms of one preassigned near/middle/far block.
"""
import numpy as np
from train import ensemble,probs,ridge,ALIGN_REF,DEAD

def crossfit(x,reward,blocks):
    n=len(x)
    seen=np.zeros(n,dtype=np.int32)
    policy_names=['po_grpo','po_rloo','po_ridge','po_knn','po_constant','po_threshold']
    select={k:np.zeros(n,bool)for k in policy_names}
    for fold in np.unique(blocks):
        test=blocks==fold
        train=~test
        assert test.sum()==3 and train.sum()==21
        seen[test]+=1
        a=x[train];b=reward[train];z=x[test]
        for method in ['grpo','rloo']:
            w=ensemble(a,b,ALIGN_REF,method)
            prob=probs(w,z,ALIGN_REF).mean(0)
            select['po_'+method][test]=prob[:,1]>.5
        select['po_ridge'][test]=ridge(a,b,z).argmax(1)>0
        select['po_knn'][test]=np.asarray([b[np.argsort(np.linalg.norm(a-q,axis=1))[:5]].mean(0).argmax()for q in z])>0
        select['po_constant'][test]=b.mean(axis=0).argmax()>0
        # Threshold evaluated only within training. Ties prefer fewer realignments.
        thresholds=np.r_[np.inf,np.arange(9.,-5.1,-.5)]
        efficiency=np.stack([np.where(a[:,0]>t,b[:,1],b[:,0])for t in thresholds]).mean(1)
        select['po_threshold'][test]=z[:,0]>thresholds[efficiency.argmax()]
    assert (seen==1).all()
    return {k:v&(np.linalg.norm(x,axis=1)>=DEAD) for k,v in select.items()}
