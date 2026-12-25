"""Train an RGB semantic foreground model using demonstration-only geometry labels."""
from vcommon import *
import torch,time
import torch.nn.functional as F
from vis import Segmenter,valid,randomize
cpu=V/'assets/demos'
def fetch(name):return np.load(cpu/(name+'.npy'))
def main(dest,steps):
    dest.mkdir()
    seed=3124
    np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    dev='cuda'
    frames=fetch('rgb');truth=fetch('seg');split=fetch('train');validity=valid(dev)
    # Training and validation are split by demonstration before sampling.
    train=np.flatnonzero(split);test=np.flatnonzero(split==0)
    model=Segmenter().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=7e-4,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=4e-5)
    class_weights=torch.tensor([1.,3.,1.3],device=dev)
    def batch(rows,cam):
        rgb=torch.from_numpy(frames[rows,cam]).to(dev).float().permute(0,3,1,2)/255.
        lab=torch.from_numpy(truth[rows,cam]).to(dev).long()
        ids=torch.as_tensor(cam,dtype=torch.long,device=dev)
        return rgb,lab,ids,validity[ids]
    @torch.no_grad()
    def assess():
        model.eval()
        report={}
        with torch.random.fork_rng():
            torch.manual_seed(5911)
            for domain in ('clean','shift'):
                c=np.zeros((3,3),np.int64)
                for q in range(0,len(test),60):
                    ix=np.repeat(test[q:q+20:3],3);cam=np.arange(len(ix))%3
                    x,y,k,w=batch(ix,cam)
                    if domain=='shift':x=randomize(x,y,w)
                    p=model(x,k,w).argmax(1)
                    mi=F.avg_pool2d(w,2)[:,0]>.5
                    c+=torch.bincount((y[mi]*3+p[mi]),minlength=9).cpu().numpy().reshape(3,3)
                iou=c.diagonal()/np.maximum(1,c.sum(0)+c.sum(1)-c.diagonal())
                report[domain]=iou.tolist()
        model.train()
        return report
    metrics=[];start=time.time()
    for step in range(1,steps+1):
        ids=np.random.choice(train,24)
        x,y,k,w=batch(ids,np.random.randint(0,3,size=len(ids)))
        xx=randomize(x,y,w)
        z=torch.where(torch.rand(len(x),1,1,1,device=dev)<.84,xx,x)
        # mild occluders and jitter to break absolute-location shortcuts
        dy,dx=np.random.randint(-4,5,2)
        z=torch.roll(z,(2*dy,2*dx),(2,3))
        y=torch.roll(y,(dy,dx),(1,2))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            p=model(z,k,w)
            loss=F.cross_entropy(p.float(),y,weight=class_weights)
            obj=p.float().softmax(1)[:,1]
            target=(y==1).float()
            loss=loss+.5*(1.-(2*(obj*target).sum()+1)/(obj.sum()+target.sum()+1))
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
        if step%100==0 or step==1:
            print('step',step,'loss',float(loss),'elapsed',round(time.time()-start),flush=True)
        if step in (500,1500,steps):
            report=assess();print('validation',step,report,flush=True)
            metrics.append(dict(step=step,**report))
            torch.save(dict(model=model.state_dict(),seed=seed,steps=step),dest/('seg%d.pt'%step))
    save(dest/'summary.json',dict(seed=seed,steps=steps,train=len(train),val=len(test),metrics=metrics,source=sha(Path(__file__)),data=sha(cpu/'ready.json')))
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
