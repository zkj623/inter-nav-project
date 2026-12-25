"""Camera-only upper-level decisions, with no access to the physics outcome."""
import numpy as np
from dataset import image_features, apply
from train import align_action, cost, probs
from grpo import design

def decide(frame, camera, weights):
    # camera images were recorded before ACT's first action on the common preparation pose
    z=apply(camera,image_features(frame))
    assert z.shape==(2,) and np.isfinite(z).all()
    def probability(method):
        return float(probs(weights['align_'+method],z,weights['align_ref']).mean(0)[0,1])
    gr=probability('grpo')
    alt=probability('rloo')
    rg=design(z)@np.array(weights['align_ridge'])
    shift=align_action(z)[0]
    d=float(np.linalg.norm(shift))
    nontrivial=d>=float(weights['dead_cm'])
    decisions=dict(
        direct=False,align_all=True,
        distance5=bool(d>=5.), forward5=bool(z[0]>=5.0),
        ridge=bool(nontrivial and rg[0,1]>rg[0,0]),
        rloo=bool(nontrivial and alt>.5),
        grpo=bool(nontrivial and gr>.5))
    return dict(estimated_cm=z,ask_shift_cm=shift,length_cm=d,
                move_cost=cost(d),p_grpo=gr,p_rloo=alt,ridge_values=rg[0],
                actions=decisions,frame_only=True,physical_execution_authorized=False)
