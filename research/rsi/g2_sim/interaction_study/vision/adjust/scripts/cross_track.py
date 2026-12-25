"""Damp cross-track components of canonical arm error only in the ACT readout.
The diagnostic prior and the two adaptive observation update rules are untouched.
"""
import torch,numpy as np
def alignment_weight(offset):
    if not(offset.locked and offset.info.get('valid')and np.linalg.norm(offset.delta)>.003):return 0.
    return .80*float(np.clip(np.max(abs(offset.prev[:14]))/.12,0.,1.))
def corrected_state(q,prior,transition,states,std,weight):
    # Calculate the local direction of the trajectory in radians from the estimated phase.
    origin=prior@states
    step=(prior@transition)@states-origin
    deviation=(q[:,:14]-origin[:,:14])*std[:14]
    tangent=step[:,:14]*std[:14]
    t=tangent/tangent.norm(dim=1,keepdim=True).clamp(min=.001)
    residual=deviation-t*(t*deviation).sum(dim=1,keepdim=True)
    conditioned=q.clone()
    conditioned[:,:14]-=weight*residual/std[:14]
    assert torch.equal(conditioned[:,14:],q[:,14:])
    return conditioned
