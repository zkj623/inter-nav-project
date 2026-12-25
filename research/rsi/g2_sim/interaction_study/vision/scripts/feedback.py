"""Secondary adaptation. Train a visual ACT policy from successful closed-loop actions.
Inputs are current camera frames and measured qpos. Never take an index at inference.
No image or state from any of the four evaluation rooms is used for training.
"""
import torch, sys, argparse, time, math
import torch.nn.functional as F
from vcommon import *
from vis import Segmenter,valid,randomize,crop_or_segment
def load_clip(p,role):
    t=np.load(p)
    assert t['split'].item()==role
    assert len(t['q'])==160 and not any(i in t['source'].item() for i in ['s01t08','s03t06','s04t07','s05t03'])
    assert t['images'].shape==(160,3,224,224,3)
    return dict(image=t['images'],mask=t['seg'],q=t['q'],action=t['actions'],source=t['source'].item(),sha=sha(p))
def train(args):
    out=V/'models'/args.name
    out.mkdir()
    step_n=args.steps
    assert step_n>=500
    np.random.seed(2367);torch.manual_seed(2367)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    device='cuda'
    net,norm,stats=official()
    parent=read(V/'models/dr.json')
    assert parent['base']==cksha and parent['variant']=='full'
    source=torch.load(V/parent['adapter'],map_location='cpu',weights_only=True)
    net.backbones[0].load_state_dict(source['backbone'],strict=True)
    net.input_proj.load_state_dict(source['input_proj'],strict=True)
    net=net.cuda().eval()
    def T(a):return torch.as_tensor(a,dtype=torch.float32,device=device)
    action_mu,action_s=T(stats['action_mean']),T(stats['action_std'])
    state_mu,state_s=T(stats['qpos_mean']),T(stats['qpos_std'])
    t0=time.time()
    extra=[load_clip(p,'empty_training_extra')for p in sorted((V/'assets/empty').glob('u??.npz'))]
    assert len(extra)==12
    room_clips=[load_clip(V/f'assets/aux/{s}.npz','training_render')for s in ('s02','s06')]
    nominal=load_clip(V/'assets/teacher/nominal.npz','source_teacher')
    for u in room_clips:assert np.array_equal(u['action'],nominal['action']) and abs(u['q']-nominal['q']).max()<.012
    # Hold two source episodes out, even from gradient updates on camera perturbations.
    dataset=extra[2:]+[nominal]+room_clips+extra[:2]
    for_test=[z['source']for z in dataset[-2:]]
    save(out/'recipe.json',dict(seed=2367,base=cksha,adapted=sha(V/parent['adapter']),
        stages=[(t['source'],t['sha'])for t in dataset],validation=for_test,config=vars(args),code=sha(Path(__file__)),
        scope='Supervision on actual ACT-C actions in independent empty training scenes plus two auxiliary room observation tracks.'))
    rgb=torch.as_tensor(np.stack([d['image']for d in dataset]),device=device)
    masks=torch.as_tensor(np.stack([d['mask']for d in dataset]),device=device)
    q=T(np.stack([d['q']for d in dataset]))
    actions=T(np.stack([d['action']for d in dataset]))
    del dataset,extra,nominal,room_clips
    def unroll(x,j):
        return net((j-state_mu)/state_s,norm(x),None,task_ids=torch.zeros(len(j),device=device,dtype=torch.long))[0]
    weights=[];back=[]
    for n,p in net.named_parameters():
        # Keep all ACT attention layers and latent machinery fixed.
        enabled=n.startswith(('backbones.','input_proj.','action_head.','input_proj_robot_state.'))
        p.requires_grad_(enabled)
        if enabled:(weights if n.startswith(('action_head.','input_proj_robot_state.'))else back).append(p)
    opt=torch.optim.AdamW([dict(params=back,lr=1.5e-5),dict(params=weights,lr=2.e-5)],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,step_n,eta_min=1.e-6)
    valid_mask=valid(device)
    batch=16
    def source_images(a,t):
        return rgb[a,t].permute(0,1,4,2,3).float()/255.
    def transform(x,lab,aux):
        im=x.flatten(0,1);v=valid_mask.repeat(len(x),1,1,1)
        # Preserve the alignment on actual auxiliary views. Mild brightness and camera noise only.
        g=torch.rand((len(x),3,1,1,1),device=device)
        light=((x.clamp(min=.0005)**(.86+.28*g))*(.8+.4*torch.rand_like(g))+.003*torch.randn_like(x)).clamp(0,1)*v.reshape(len(x),3,1,224,224)
        synthetic=randomize(im,lab.flatten(0,1),v).reshape_as(x)
        x=torch.where(aux[:,None,None,None,None],light,synthetic)
        return torch.where((torch.rand(len(x),1,1,1,1,device=device)<.18),im.reshape_as(x),x)
    @torch.no_grad()
    def evaluate():
        ans={}
        with torch.random.fork_rng():
            torch.manual_seed(202)
            for mode in ['clean','shift','source_rooms']:
                total=[]
                for start in range(0,160,16):
                    t=torch.arange(start,start+16,device=device)
                    a=(t%2)+(11 if mode=='source_rooms' else 13)
                    x=source_images(a,t)
                    if mode=='shift':x=transform(x,masks[a,t],a<0)
                    v=unroll(x,q[a,t])
                    err=abs(v[:,:10]*action_s+action_mu-actions[a,t,:10])
                    total.append(err)
                y=torch.cat(total)
                ans[mode]=dict(arm=float(y[:,:,:14].mean()),grip=float(y[:,:,14:].mean()),p95=float(y.quantile(.95)))
        return ans
    metrics=[];log=[]
    for it in range(1,step_n+1):
        a=torch.randint(0,11,(batch,),device=device)
        a[:6]=torch.randint(11,13,(6,),device=device)
        t=torch.randint(0,160,(batch,),device=device)
        t[::3]=torch.randint(15,55,(len(t[::3]),),device=device)
        x=transform(source_images(a,t),masks[a,t],a>=11)
        j=q[a,t]
        noise=torch.randn_like(j)*T([.003]*14+[.014]*2)
        j=j+noise*torch.rand(batch,1,device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):pred=unroll(x,j)
        delta=pred.float()-(actions[a,t]-action_mu)/action_s
        # Receding horizon uses only the first 10 of 50 predicted targets.
        h=F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.007,reduction='none')
        loss=h[:,:10].mean()+.15*h[:,10:].mean()+.22*h[:,:10,14:].mean()+.08*(delta[:,1:10]-delta[:,:9]).abs().mean()
        loss.backward();g=torch.nn.utils.clip_grad_norm_(weights+back,1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if it==1 or it%150==0:
            log.append(dict(step=it,loss=float(loss),grad=float(g)))
            print('feedback',it,round(float(loss),6),round(time.time()-t0),flush=True)
        if it in [500,step_n//2,step_n]:
            m=evaluate()
            metrics.append(dict(step=it,**m))
            print('eval',it,m,flush=True)
            # Saving a learned parameter patch. No RGB, states, trajectories or labels.
            params={k:v.detach().cpu()for k,v in net.named_parameters()if v.requires_grad}
            torch.save(dict(trained=params,steps=it),out/('stage%d.pt'%it))
    table(out/'curve.csv',log);save(out/'validation.json',metrics)
    adapter='models/'+args.name+'/stage%d.pt'%step_n
    save(V/'models'/(args.name+'.json'),dict(variant='full',kind='feedback',adapter=adapter,base=cksha,
        dependencies=['scripts/policy_feedback.py',adapter],steps=step_n,aux=True))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('name');cli.add_argument('--steps',type=int,default=4500)
    train(cli.parse_args())
