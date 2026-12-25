from pathlib import Path
import torch,numpy as np
from cross_cpu import CrossTrackACT
from span_limit import make_offset
class SpanACT(CrossTrackACT):
    def __init__(self,root,spatial,cpu,variant,verify=False):
        super().__init__(spatial,cpu,verify)
        self.condition=variant
        self.offset=make_offset(Path(spatial)/'policies',Path(root)/'assets',variant)
        self.reset()
    @torch.inference_mode()
    def predict(self,images,qpos):
        if images.dtype!=np.uint8 or images.shape!=(3,224,224,3):raise ValueError('Expected three RGB images')
        if qpos.shape!=(16,)or not np.isfinite(qpos).all():raise ValueError('Measured qpos expected')
        actual=qpos.astype('f8')
        self.offset.check_width(actual)
        if self.condition=='guard':self.offset.update_wrist(images[1:],actual)
        return super().predict(images,qpos)
