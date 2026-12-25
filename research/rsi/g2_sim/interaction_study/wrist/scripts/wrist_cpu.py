"""CPU sensor-only adapter. Intended for simulation research only."""
from pathlib import Path
import json,sys,torch,numpy as np
from cross_cpu import CrossTrackACT
from wrist_servo import WristPosition
class WristACT(CrossTrackACT):
    def __init__(self,root,spatial,cpu,variant='servo',verify=False):
        super().__init__(spatial,cpu,verify)
        self.offset=WristPosition(Path(spatial)/'policies',Path(root)/'assets',variant)
        self.reset()
    @torch.inference_mode()
    def predict(self,images,qpos):
        if images.dtype!=np.uint8 or images.shape!=(3,224,224,3):raise ValueError('Expected 3 RGB frames at 224 square')
        if qpos.shape!=(16,)or not np.isfinite(qpos).all():raise ValueError('Invalid joint sample')
        self.offset.update_wrist(images[1:],np.asarray(qpos,dtype='f8'))
        return super().predict(images,qpos)
