"""Pure function of current pixels and qpos. No callbacks to the simulator, trajectory or timestep."""
from pathlib import Path
import hashlib,json,os
import torch,numpy as np
from vis import Segmenter,valid,crop_or_segment,roi,masks
def load(path):
    return json.loads(Path(path).read_text())
def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class Controller:
    def __init__(self,base,normalize,stats,directory,mode,spec_sha):
        self.net=base.eval()
        self.normalize=normalize
        self.ids=torch.arange(3,device='cuda')
        self.v=valid('cuda')
        self.mode=mode
        self.path=Path(directory)
        spec=self.path/'protocol'/(mode+'.json')
        assert hash_file(spec)==spec_sha
        config=load(spec)
        assert all(hash_file(self.path/k)==v for k,v in config['files'].items())
        cfg=config['params']
        self.view=cfg['variant']
        self.seg=None
        self.transform=None
        if cfg.get('segmenter'):
            self.seg=Segmenter()
            self.seg.load_state_dict(torch.load(self.path/cfg['segmenter'],map_location='cpu',weights_only=True)['model'],strict=True)
            self.seg=self.seg.cuda().eval()
        if cfg.get('adapter'):
            payload=torch.load(self.path/cfg['adapter'],map_location='cpu',weights_only=True)
            if cfg['kind']=='backbone':
                self.net.backbones[0].load_state_dict(payload['backbone'],strict=True)
                if 'input_proj'in payload:self.net.input_proj.load_state_dict(payload['input_proj'],strict=True)
            elif cfg['kind']=='feedback':
                expected={k for k,p in self.net.named_parameters() if k.startswith(('backbones.','input_proj.','action_head.','input_proj_robot_state.'))}
                assert set(payload['trained'])==expected and payload['steps']==cfg['steps']
                with torch.no_grad():
                    for k,p in self.net.named_parameters():
                        if k in expected:p.copy_(payload['trained'][k])
            else:raise ValueError(cfg['kind'])
        assert stats['assets']==['basket_woven'] and self.view in ('full','local','seg','joint')
    @torch.inference_mode()
    def step(self,images,q,task):
        assert task==0 and images.shape==(3,224,224,3)
        im=torch.from_numpy(images).permute(0,3,1,2).cuda().float()/255.
        view,prob=crop_or_segment(im,self.view,self.ids,self.v,self.seg)
        qr=torch.tensor(q,dtype=torch.float32,device='cuda').unsqueeze(0)
        t=torch.zeros(1,dtype=torch.long,device='cuda')
        pred=self.net(qr,self.normalize(view.unsqueeze(0)),None,task_ids=t)[0][0]
        assert pred.shape==(50,16)
        return pred.cpu().numpy(),view.cpu().numpy(),(prob.cpu().numpy() if prob is not None else None)
