"""Fit a recurrent mapper between current visual features and the ACT-C camera vocabulary.
Supervision uses paired visual features, never a trajectory index or motor target at deployment.
"""
from vcommon import *
from memory import *
import time
D=V/'assets/canonical'
def load_tensor(name):return torch.load(D/(name+'.pt'),map_location='cpu',weights_only=True)
def main():
 torch.set_num_threads(5);torch.manual_seed(407);np.random.seed(407)
 t0=time.time();dest=V/'models/memory'
 dest.mkdir()
 previous=torch.load(V/'models/latent/encoder.pt',map_location='cpu',weights_only=True)
 del previous['encoder']
 basis=previous['basis'];mu=previous['bias'];scale=previous['vstd']
 train=['nominal']+['u%02d'%i for i in range(3,13)]+['s02','s06']
 valid=['u01','u02']
 obs=[];qs=[];coeff=[];lineage={}
 for s in train+valid:
    d=load_tensor(s);lineage[s]=d['source']
    obs.append(((d['inputs']-previous['center'])/previous['scale']).float())
    qs.append(d['state'])
    if s in ['s02','s06']:
        assert (qs[0]-d['state']).abs().max()<.1
        coeff.append(coeff[0].clone())
    else:
        coeff.append(((d['tokens'].float()-mu)@basis.T)/scale)
 X=torch.stack(obs);Q=torch.stack(qs);Y=torch.stack(coeff)
 assert Q.shape==(15,160,16) and Y.shape==(15,160,48)
 model=VisualMemory()
 optimizer=torch.optim.AdamW(model.parameters(),lr=.00145,weight_decay=.00015)
 steps=3200
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.000035)
 vals=[];norm=mu.norm()
 sim_cost=(scale/scale.mean()).clamp(.6,6.)
 for step in range(1,steps+1):
    # Time warps discourage a recurrent clock and force temporal visual registration.
    ii=torch.randint(0,11,(8,));ii[0:3]=torch.randint(11,13,(3,))
    time_index=torch.arange(160).expand(8,-1).clone()
    if step%3!=0:
        factor=torch.rand((4,1))*.3+.85
        speed=torch.clamp(factor+.45*torch.randn((4,160)),min=.08)
        tm=(speed.cumsum(1)-speed[:,0:1]).round().long().clamp(0,159)
        time_index[2:6]=tm
    src=ii[:,None];v=torch.randint(0,3,(8,1)).expand(8,160).clone();v[0]=0;v[-1]=0
    # Hold some windows still and randomly resample another augmentation of each frame.
    v[3:5]=torch.randint(0,3,(2,160))
    x=X[src,time_index,v]
    x=x+.04*torch.randn_like(x)
    q=Q[src,time_index]
    q=q+torch.randn_like(q)*torch.tensor([.009]*14+[.03]*2)
    z=Y[src,time_index]
    a,_=model(x,q)
    loss=(F.smooth_l1_loss(a,z,reduction='none',beta=.04)*sim_cost).mean()
    loss+=.10*((a[:,1:]-a[:,:-1]-z[:,1:]+z[:,:-1]).abs()*sim_cost).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step();sched.step()
    if step==1 or step%200==0:
        with torch.no_grad():
            def calc(v):
                a,_=model(v,Q[-2:])
                return float(((a-Y[-2:])*scale).norm(dim=-1).mean()/norm)
            r=dict(step=step,loss=float(loss),clean=calc(X[-2:,:,0]),shift=calc(X[-2:,:,1]),freeze=calc(X[-2:,:1,0].expand(-1,160,-1,-1,-1,-1)))
            vals.append(r);print(r,round(time.time()-t0),flush=True)
 previous.update(encoder=model.state_dict(),joint=True)
 torch.save(previous,dest/'encoder.pt')
 save(dest/'summary.json',dict(code=sha(Path(__file__)),parent=sha(V/'models/latent/encoder.pt'),train=train,val=valid,source=lineage,stats=vals))
 save(V/'models/memory.json',dict(variant='recurrent',kind='memory',base=cksha,adapter='models/memory/encoder.pt',segmenter='models/seg01/seg3200.pt',
     dependencies=['models/memory/encoder.pt','models/seg01/seg3200.pt','scripts/canonical.py','scripts/memory.py','scripts/policy_memory.py']))
if __name__=='__main__':main()
