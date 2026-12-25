"""Adapter for the same ACT observation and normalization contract."""
import json
from pathlib import Path
import torch,numpy as np
from policy_lead import Controller as Base
from position_feedback import Position
from vis import valid
class Controller(Base):
    def __init__(self,base,normalize,stats,directory,mode,spec_sha):
        super().__init__(base,normalize,stats,directory,mode,spec_sha)
        assert stats.get('action_representation')!='arm_delta_from_current_qpos_gripper_absolute'
        s=stats['norm_by_asset']['basket_woven']
        self.qm,self.qs,self.am,self.a=np.array(s['qpos_mean']),np.array(s['qpos_std']),np.array(s['action_mean']),np.array(s['action_std'])
        self.offset=Position(Path(directory)/'spatial/policies')
        self.log=None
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
        targets,vis,_=super().step(images,norm,task)
        corrected,self.log=self.offset.command(targets*self.a+self.am)
        return (corrected-self.am)/self.a,vis,None
