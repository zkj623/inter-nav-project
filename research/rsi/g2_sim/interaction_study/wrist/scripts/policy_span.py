from pathlib import Path
import torch,json
from cross_policy_batched import Controller as Track
from span_limit import make_offset
class Controller(Track):
    def __init__(self,base,normalize,stats,directory,mode,spec_sha):
        super().__init__(base,normalize,stats,directory,mode,spec_sha)
        folder=Path(directory)
        self.condition=json.loads((folder/'protocol'/(mode+'.json')).read_text())['params']['span_condition']
        self.offset=make_offset(folder/'spatial/policies',folder/'assets',self.condition)
    @torch.inference_mode()
    def step(self,images,q,task):
        actual=(q*self.qs+self.qm).reshape(16)
        self.offset.check_width(actual)
        if self.condition=='guard':self.offset.update_wrist(images[1:],actual)
        return super().step(images,q,task)
