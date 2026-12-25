"""Keep all other registration, robot limits, ACT and information sources fixed."""
import torch,numpy as np
from spatial_policy import Controller as Registered
from policy_lead import Controller as Lead
from vis import valid
from canonical import decode
from adaptive_horizon import Preview
from cross_track import corrected_state,alignment_weight
class Controller(Registered):
    def __init__(self,*args):
        super().__init__(*args)
        self.tracker=Preview()
    @torch.inference_mode()
    def step(self,images,q,task):
        assert task==0 and images.shape==(3,224,224,3)
        physical=q*self.qs+self.qm
        unshifted=self.offset.correct_state(physical)
        norm=(unshifted-self.qm)/self.qs
        if self.offset.seeing(unshifted):
            head=torch.from_numpy(images[:1]).permute(0,3,1,2).cuda().float()/255.
            prob=self.model.seg(head,torch.zeros(1,device=head.device,dtype=torch.long),valid(head.device)[:1]).float().softmax(1)
            self.offset.observe(images[0],prob[0,1].cpu().numpy())
        targets,vis,_=Lead.step(self,images,norm,task)
        # Use the same observation update and a separate readout, never advance the filter twice.
        d=self.model.s;next_prior=self.model.previous.reshape(1,96)@d['transition']
        diag=self.tracker.measure(physical,next_prior[0].cpu().numpy(),self.offset)
        w=diag['blend']
        gain=alignment_weight(self.offset)
        diag['cross_weight']=gain
        diag['joint_input_adjustment_rad']=0.
        if w>0. or gain>0.:
            ahead=(next_prior@d['transition'])@d['transition']
            pos=(1.-w)*next_prior+w*ahead
            tok=((pos@d['codes'])@d['basis']+d['bias']).reshape(1,3,512,7,7)
            j=torch.as_tensor(norm,device='cuda',dtype=torch.float32).reshape(1,16)
            scale=torch.tensor(self.qs,device=j.device,dtype=j.dtype)
            result=corrected_state(j,next_prior,d['transition'],d['state'],scale,gain)
            diag['joint_input_adjustment_rad']=float(((result-j)*scale).abs().max().item())
            targets=decode(self.model.net,tok,result,d['position'])[0].cpu().numpy()
        corrected,self.log=self.offset.command(targets*self.a+self.am)
        self.log['preview']=diag
        return (corrected-self.am)/self.a,vis,None
