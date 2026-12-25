"""Visual distillation into ACT-C. Train only image backbone and projection, never the decoder.
No test-room data loader is reachable from this file.
"""
from vcommon import *
import argparse,time,torch,copy,random
import torch.nn.functional as F
from vis import Segmenter, valid, crop_or_segment, randomize

def variant(args):
    return 'joint' if args.segment else 'full'
def image(x):
    return x.permute(0,1,4,2,3).float()/255.
def read_control():
    f=V/'assets/teacher/nominal.npz'
    t=np.load(f)
    assert t['split'].item()=='source_teacher' and t['source'].item()=='station_nominal_90_v1'
    assert len(t['images'])==160
    return {k:t[k]for k in ('images','q','actions','seg')}

def freeze_actor(net):
    net.eval()
    for p in net.parameters():p.requires_grad_(False)
    for module in [net.backbones[0],net.input_proj]:
        for p in module.parameters():p.requires_grad_(True)

class Source:
    def __init__(self,args,norm):
        base=V/'assets/demos'
        meta=read(base/'ready.json')
        ids={r['idx'] for r in meta['labels']if r['split']=='train'}
        assert len(ids)==64
        def a(k):return np.load(base/(k+'.npy'))
        split=a('train').astype(bool)
        src=a('source')
        assert set(src[split])==ids and set(src[~split]).isdisjoint(ids)
        sub=np.arange(0,len(src),2)
        self.n=len(sub)
        self.train=torch.as_tensor(np.flatnonzero(split[sub]),device='cuda')
        self.test=torch.as_tensor(np.flatnonzero(~split[sub]),device='cuda')
        self.rgb=torch.as_tensor(a('rgb')[::2].copy(),device='cuda')
        self.mask=torch.as_tensor(a('seg')[::2].copy(),device='cuda')
        self.q=torch.as_tensor((a('q')[sub]-norm['qpos_mean'])/norm['qpos_std'],device='cuda',dtype=torch.float32)
        self.extra=None;self.anchors=None
        if args.aux:
            nom=read_control()
            self.anchors={k:torch.as_tensor(v,device='cuda') for k,v in nom.items()}
            self.anchors['q']=((self.anchors['q']-torch.tensor(norm['qpos_mean'],device='cuda'))/torch.tensor(norm['qpos_std'],device='cuda')).float()
            self.extra={}
            for key in ('s02','s06'):
                t=np.load(V/'assets/aux'/(key+'.npz'))
                assert t['source'].item()=='aux_'+key and t['split'].item()=='training_render'
                n=min(len(t['images']),len(self.anchors['q']))
                diff=abs(t['q'][:n]-nom['q'][:n]).max(1)
                keep=np.flatnonzero(diff<.012)
                print('aux source',key,len(keep),n,flush=True)
                assert len(keep)>25
                self.extra[key]=dict(images=torch.as_tensor(t['images'][:n],device='cuda'),seg=torch.as_tensor(t['seg'][:n],device='cuda'),indices=torch.as_tensor(keep,device='cuda'))
        print('dataset',self.n,len(self.train),len(self.test),flush=True)

def train(args):
    assert 0<args.steps<=30000 and args.batch<=32
    dest=V/'models'/args.tag
    dest.mkdir()
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    start=time.time()
    net,normalize,norm=official()
    dev='cuda'
    net=net.to(dev).eval()
    std=torch.tensor(norm['action_std'],device=dev,dtype=torch.float)
    segmenter=None
    method=variant(args)
    if args.segment:
        segmenter=Segmenter()
        segmenter.load_state_dict(torch.load(V/args.segment,map_location='cpu',weights_only=True)['model'])
        segmenter=segmenter.to(dev).eval()
    dataset=Source(args,norm)
    info=dict(recipe=vars(args),base=cksha,code=sha(Path(__file__)),model=sha(X/'g2_act_model.py'),
         augment=sha(V/'scripts/vis.py'),split=sha(V/'assets/demos/ready.json'),actor='wb19c_65k',
         labels='ACT-C outputs and projected visual tokens at 64 source demonstrations',
         train_cameras=['source only'] if not args.aux else ['source','S02-T05','S06-T06'])
    save(dest/'recipe.json',info)
    print('GPU',torch.cuda.get_device_name(),'loading s',round(time.time()-start),flush=True)
    features=[]
    handle=net.input_proj.register_forward_hook(lambda m,ins,out: features.append(out))
    def actor(x,q):
        features.clear()
        pred=net(q,normalize(x),None,task_ids=torch.zeros(len(q),dtype=torch.long,device=dev))[0]
        assert len(features)==3
        return pred,torch.stack(features,1)
    @torch.no_grad()
    def targets(rgb,q):
        feats=None;actions=[]
        for i in range(0,len(rgb),32):
            imgs=image(rgb[i:i+32])
            z,f=actor(imgs,q[i:i+32])
            if feats is None:feats=torch.empty((len(rgb),*f.shape[1:]),device=dev,dtype=torch.float16)
            feats[i:i+len(f)]=f.half()
            actions.append(z)
        return torch.cat(actions),feats
    target,teacher=targets(dataset.rgb,dataset.q)
    if args.aux:
        refs=dataset.anchors
        ref_act,ref_f=targets(refs['images'],refs['q'])
    print('teacher tokens',list(teacher.shape),'elapsed',round(time.time()-start),flush=True)
    freeze_actor(net)
    params=[p for p in net.parameters()if p.requires_grad]
    print('trainable',sum(p.numel()for p in params),flush=True)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=args.lr*.05)
    win=valid(dev)
    @torch.no_grad()
    def views(x,mask,clean=False,aux_input=False):
        n=len(x)
        ids=torch.arange(3,device=dev).repeat(n)
        original=x.flatten(0,1)
        w=win[ids]
        if clean:z=original
        elif aux_input:
            z=randomize(original,mask.flatten(0,1),w,strength=.16,background=False)
            z=torch.where(torch.rand(n,1,1,1,1,device=dev)<.45,z.reshape_as(x),x).flatten(0,1)
        else:
            aug=randomize(original,mask.flatten(0,1),w)
            z=torch.where(torch.rand(n,1,1,1,1,device=dev)<.12,x,aug.reshape_as(x)).flatten(0,1)
        z,_=crop_or_segment(z,method,ids,w,segmenter)
        return z.reshape_as(x)
    @torch.no_grad()
    def assess():
        report={}
        with torch.random.fork_rng():
            torch.manual_seed(225)
            for kind in ('clean','augmented'):
                errs=[]
                for ids in dataset.test.split(16):
                    x=views(image(dataset.rgb[ids]),dataset.mask[ids],clean=kind=='clean')
                    est,_=actor(x,dataset.q[ids]);errs.append(abs(est[:,:10]-target[ids,:10])*std)
                a=torch.cat(errs);report[kind]=dict(arm=float(a[:,:,:14].mean()),hand=float(a[:,:,14:].mean()),p95=float(a.quantile(.95)))
        return report
    checkpoint=sorted({min(args.steps,500),args.steps//2,args.steps})
    log=[]
    def save_step(it):
        d=dict(step=it,backbone=net.backbones[0].state_dict(),input_proj=net.input_proj.state_dict())
        p=dest/('step%05d.pt'%it);tmp=p.with_suffix('.incomplete');torch.save(d,tmp);tmp.replace(p)
    hist=[]
    for it in range(1,args.steps+1):
        ids=dataset.train[torch.randint(len(dataset.train),(args.batch,),device=dev)]
        x=views(image(dataset.rgb[ids]),dataset.mask[ids])
        q=dataset.q[ids];truth=target[ids];gold=teacher[ids]
        if args.aux:
            k=args.batch//3
            aux=dataset.extra['s02'if it%2==0 else 's06'];pool=aux['indices']
            pick=pool[torch.randint(len(pool),(k,),device=dev)]
            x[:k]=views(image(aux['images'][pick]),aux['seg'][pick],aux_input=True)
            q[:k]=refs['q'][pick]
            truth[:k]=ref_act[pick];gold[:k]=ref_f[pick]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            out,f=actor(x,q)
        delta=out.float()-truth
        # Match the teacher in normalized action and visual-token space. Decoder weights never change.
        loss_act=delta[:,:10].abs().mean()+.35*delta.abs().mean()+.2*delta[:,:10,14:].abs().mean()
        f=f.float();gold=gold.float()
        loss_f=(f-gold).abs().mean()/(gold.abs().mean()+1e-6)
        loss=loss_act+args.feature*loss_f
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if it==1 or it%100==0:
            log.append(dict(step=it,loss=float(loss),feature=float(loss_f),act=float(loss_act),arm=float((delta[:,:10].abs()*std)[:,:,:14].mean()),grad=float(g)))
            print('train',it,'loss',round(float(loss),5),'arm',round(log[-1]['arm'],5),'seconds',round(time.time()-start),'MiB',torch.cuda.max_memory_allocated()//1048576,flush=True)
        if it in checkpoint:
            save_step(it)
            report=assess()
            hist.append(dict(step=it,**report));print('validation',it,report,flush=True)
    handle.remove()
    table(dest/'curve.csv',log)
    save(dest/'validation.json',hist)
    deps=['scripts/policy_v1.py','models/'+args.tag+'/step%05d.pt'%args.steps]
    if args.segment:deps.append(args.segment)
    save(V/'models'/(args.tag+'.json'),dict(variant=method,kind='backbone',segmenter=args.segment,
             adapter=deps[1],base=cksha,dependencies=deps,steps=args.steps,aux=args.aux))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('--steps',type=int,default=6000)
    cli.add_argument('--batch',type=int,default=12)
    cli.add_argument('--seed',type=int,default=20261224)
    cli.add_argument('--lr',type=float,default=.000025)
    cli.add_argument('--feature',type=float,default=.14)
    cli.add_argument('--segment')
    cli.add_argument('--aux',action='store_true')
    train(cli.parse_args())
