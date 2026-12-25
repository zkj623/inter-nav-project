"""Feed the frozen ACT decoder with a representation computed from the current input."""
from pathlib import Path
import json,hashlib
import torch,numpy as np
from canonical import CanonicalPolicy
from vis import Segmenter
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Controller:
    def __init__(self,base,normalize,stats,directory,mode,spec_sha):
        root=Path(directory);f=root/'protocol'/(mode+'.json')
        assert digest(f)==spec_sha
        recipe=json.loads(f.read_text());assert all(digest(root/p)==s for p,s in recipe['files'].items())
        cfg=recipe['params']
        segment=Segmenter()
        segment.load_state_dict(torch.load(root/cfg['segmenter'],map_location='cpu',weights_only=True)['model'])
        state=torch.load(root/cfg['adapter'],map_location='cpu',weights_only=True)
        self.model=CanonicalPolicy(base.eval(),segment.cuda().eval(),state,'cuda')
    @torch.inference_mode()
    def step(self,images,q,task):
        assert task==0
        v=torch.from_numpy(images).permute(0,3,1,2).cuda().float()[None]/255.
        j=torch.as_tensor(q,device='cuda',dtype=torch.float32).reshape(1,16)
        actions,maps=self.model(v,j)
        return actions[0].cpu().numpy(),maps[0].cpu().numpy(),None
