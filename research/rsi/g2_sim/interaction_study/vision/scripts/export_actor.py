"""Export a CPU-capable ACT step. All recurrent state is explicit; no reference sequence or instruction buffer."""
from vcommon import *
import torch,cv2,h5py
from torch import nn
from canonical import summary,decode
from vis import Segmenter
from audit_vision import frame

class Step(nn.Module):
    def __init__(self,base,seg,state,norm,lead):
        super().__init__()
        self.actor=base.eval();self.seg=seg.eval()
        for key in ('bias','basis','codes','visual','transition','state','noise','center','scale','position','prior'):
            self.register_buffer(key,state[key])
        for key in ('qpos_mean','qpos_std','action_std','action_mean'):
            self.register_buffer(key,torch.tensor(norm[key],dtype=torch.float64))
        self.lookahead=lead
    def forward(self,images,joints,predicted):
        # The carried filter value is a predictive prior before the new observation.
        x=images.permute(0,3,1,2).float().unsqueeze(0)/255.
        q=((joints.double()-self.qpos_mean)/self.qpos_std).float().reshape(1,16)
        s=summary(x,self.seg)
        r=((s-self.center)/self.scale).reshape(1,-1)
        z=(r[:,None,:]-self.visual).reshape(1,self.visual.shape[0],3,-1)
        d=(z**2).mean(-1).clamp(max=4.).mean(-1).view(1,-1,3).min(-1).values
        contrast=d-d.min(-1,keepdim=True).values
        delta=(q[:,None]-self.state)/self.noise
        likelihood=-2.75*delta.square().clamp(max=16.).mean(-1)-45.*contrast
        post=(likelihood+predicted.clamp_min(1.e-27).log()).softmax(-1)
        new=post@self.transition
        stage=new if self.lookahead else post
        tokens=((stage@self.codes)@self.basis+self.bias).reshape(1,3,512,7,7)
        prediction=decode(self.actor,tokens,q,self.position)[0]
        result=prediction.double()*self.action_std+self.action_mean
        return result.float(),new.squeeze(0),s[0,:,0]

def export(mode):
    assert mode in ('lead','filter')
    dest=V/'deploy'/mode;dest.mkdir(parents=True)
    torch.manual_seed(983);torch.set_num_threads(4)
    actor,normalize,stats=official()
    seg=Segmenter()
    seg.load_state_dict(torch.load(V/'models/seg01/seg3200.pt',map_location='cpu',weights_only=True)['model'])
    state=torch.load(V/'models/observer/encoder.pt',map_location='cpu',weights_only=True)
    proto=read(V/'protocol'/(mode+'.json'))
    assert all(sha(V/name)==v for name,v in proto['files'].items())
    from observer_lead import Observer as Forecast
    from filter_net import Observer as Current
    check=(Forecast if mode=='lead' else Current)(actor,seg.eval(),state,'cpu')
    step=Step(actor,seg,state,stats,mode=='lead').eval()
    sample=np.load(V/'assets/teacher/nominal.npz')
    xs=sample['images'];qs=sample['q']
    prior=step.prior.clone()
    args=(torch.from_numpy(xs[0]),torch.tensor(qs[0],dtype=torch.float32),prior)
    with torch.no_grad():
        compiled=torch.jit.trace(step,args,strict=True,check_trace=False)
        target=dest/'actor.pt'
        torch.jit.save(compiled,str(target))
        model=torch.jit.load(str(target)).eval()
        np.save(dest/'initial.npy',prior.numpy(),allow_pickle=False)
        errors=[]
        for i in (0,1,4,10,13,21,30,65,100,118,155):
            inp=torch.from_numpy(xs[i]);j=torch.tensor(qs[i],dtype=torch.float32)
            orig=check(inp.permute(0,3,1,2).float()[None]/255.,((j.double()-step.qpos_mean)/step.qpos_std).float()[None])[0][0].double()
            ref=orig*step.action_std+step.action_mean
            a,prior,attention=model(inp,j,prior)
            assert list(a.shape)==[50,16]and abs(float(prior.sum())-1.)<.00001
            errors.append(float(abs(a-ref).max()))
        print('compiled',mode,'abs error',max(errors),'size',target.stat().st_size,flush=True)
        assert max(errors)<.0003
        save(dest/'export.json',dict(variant=mode,policy=sha(target),prior=sha(dest/'initial.npy'),spec=sha(V/'protocol'/(mode+'.json')),
            code=sha(Path(__file__)),step_max_error=max(errors),torch=torch.__version__,execution_authorized=False))
if __name__=='__main__':export(sys.argv[1])
