"""Extra CPU-trained low-rank visual adapter. Reconstruct clean ACT feature maps, never motor trajectories."""
from vcommon import *
from canonical import *
import numpy as np,time
D=V/'assets/canonical'
def load_tensor(name):return torch.load(D/(name+'.pt'),map_location='cpu',weights_only=True)
def fit(args):
    torch.manual_seed(69);np.random.seed(69);torch.set_num_threads(5)
    out=V/'models'/args.name;out.mkdir()
    t0=time.time()
    splits=['nominal']+['u%02d'%i for i in range(1,13)]+['s02','s06']
    vals=['u01','u02']
    core=[n for n in splits if n not in vals]
    assert args.name in ('latent','optical')
    joint=args.name=='latent'
    source={s:load_tensor(s)for s in splits}
    for s in ['s02','s06']:
        assert torch.amax(abs(source[s]['state']-source['nominal']['state']))<.1
        source[s]['tokens']=source['nominal']['tokens']
    stack=lambda names,field:torch.stack([source[s][field]for s in names])
    visual=stack(core,'inputs').float()
    labels=stack(core,'tokens').float()
    assert labels.shape==(len(core),160,3*512*7*7)
    feat=labels[:-2].flatten(0,1)
    mu=feat.mean(0)
    # Rank-48 factors across independent clean ACT episodes. No indexing by time at deployment.
    _,s,v=torch.pca_lowrank(feat-mu,q=56,niter=3,center=False)
    basis=v[:,:48].T.contiguous()
    variance=float((s[:48]**2).sum()/torch.square(feat-mu).sum())
    print('variance',variance,flush=True)
    coeff=(labels-mu)@basis.T
    scale=coeff.flatten(0,1).std(0).clamp_min(.01)
    y=coeff/scale
    state=stack(core,'state').float()
    center=visual.mean((0,1,2))
    sd=visual.flatten(0,2).std(0).clamp_min(.1)
    visual=(visual-center)/sd
    valid=(stack(vals,'inputs').float()-center)/sd
    valid_y=((stack(vals,'tokens').float()-mu)@basis.T)/scale
    valid_state=stack(vals,'state')
    rank=48;net=AdaptEncoder(rank,joint)
    opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=4.e-5)
    history=[]
    for it in range(1,args.steps+1):
        b=64
        row=torch.randint(0,len(core),(b,))
        row[:18]=torch.randint(len(core)-2,len(core),(18,))
        phase=torch.randint(0,160,(b,))
        phase[::4]=torch.randint(6,57,(b//4,))
        kind=torch.randint(0,3,(b,))
        kind[:12]=0
        v=visual[row,phase,kind]
        v=v+torch.randn_like(v)*.035
        q=state[row,phase]
        q=q+torch.randn_like(q)*torch.tensor([.013]*14+[.045]*2)
        target=y[row,phase]
        out_y=net(v,q)
        err=F.smooth_l1_loss(out_y,target,beta=.05,reduction='none')
        loss=(err*(scale/scale.mean()).clamp(.5,8.)).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();scheduler.step()
        if it==1 or it%500==0:
            with torch.no_grad():
                def ve(p):
                    pred=net(valid[:,:,p].flatten(0,1),valid_state.flatten(0,1))
                    return float(((pred-valid_y.flatten(0,1))*scale).norm(dim=1).mean()/mu.norm())
                history.append(dict(step=it,train=float(loss),relative_clean=ve(0),relative_shift=ve(1)))
                print(history[-1],round(time.time()-t0),flush=True)
    net.eval()
    package=dict(joint=joint,encoder=net.state_dict(),bias=mu,basis=basis,position=source['nominal']['position'],
                  center=center,scale=sd,vstd=scale)
    path=out/'encoder.pt';torch.save(package,path)
    assert set(package)=={'joint','encoder','bias','basis','position','center','scale','vstd'}
    save(out/'summary.json',dict(variance=variance,train=core,validation=vals,history=history,rank=rank,
                                 sources={s:source[s]['source']for s in splits},steps=args.steps))
    cfg=dict(kind=args.name,variant='canonical',base=cksha,adapter='models/'+args.name+'/encoder.pt',segmenter='models/seg01/seg3200.pt')
    cfg['dependencies']=[cfg['adapter'],cfg['segmenter'],'scripts/canonical.py','scripts/policy_latent.py']
    save(V/'models'/(args.name+'.json'),cfg)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('name',choices=['latent','optical']);cli.add_argument('--steps',type=int,default=6500)
    fit(cli.parse_args())
