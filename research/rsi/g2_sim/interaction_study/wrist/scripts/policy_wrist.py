"""Online adapter around the frozen cross-track ACT controller."""
from pathlib import Path
import json
import torch,numpy as np
from cross_policy_batched import Controller as Previous
from wrist_servo import WristPosition
class Controller(Previous):
    def __init__(self,base,normalize,stats,directory,mode,spec_sha):
        super().__init__(base,normalize,stats,directory,mode,spec_sha)
        folder=Path(directory)
        variant=json.loads((folder/'protocol'/(mode+'.json')).read_text())['params']['wrist']
        self.offset=WristPosition(folder/'spatial/policies',folder/'assets',variant)
    @torch.inference_mode()
    def step(self,images,q,task):
        self.offset.update_wrist(images[1:],(q*self.qs+self.qm).reshape(16))
        return super().step(images,q,task)
