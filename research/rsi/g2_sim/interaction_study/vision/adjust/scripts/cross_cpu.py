"""Extra observation-driven forecast readout on the two already bundled CPU packages."""
from pathlib import Path
import os,sys
import torch,numpy as np
from adaptive_horizon import Preview
from cross_track import corrected_state,alignment_weight
HERE=Path(__file__).resolve().parent
SIBLINGS=HERE.parent
sys.path.insert(0,str(SIBLINGS/'Genie02-ACT-Spatial'))
from spatial_cpu import RegisteredACT
from vis import valid

def readout(m,joints,prior,alpha,gain=0.):
    # Use the actual traced submodules of the same saved ACT model.
    a=m.actor
    q=((torch.as_tensor(joints,dtype=torch.float64)-m.qpos_mean)/m.qpos_std).float()[None]
    next_prior=prior[None]
    if gain>0.:q=corrected_state(q,next_prior,m.transition,m.state,m.qpos_std.float(),gain)
    advanced=(next_prior@m.transition)@m.transition
    z=(1.-alpha)*next_prior+alpha*advanced
    f=((z@m.codes)@m.basis+m.bias).reshape(1,3,512,7,7)
    x=torch.cat(f.unbind(1),3)
    pos=torch.cat([m.position]*3,3)
    style=a.latent_out_proj(torch.zeros(1,32))
    arm=a.input_proj_robot_state(q)+a.task_embedding(torch.zeros(1,dtype=torch.long))
    layers=a.transformer(a.query_embed.weight,a.additional_pos_embed.weight,x,pos,style,arm)
    y=a.action_head(layers[0])[0]
    return (y.double()*m.action_std+m.action_mean).numpy()

class CrossTrackACT(RegisteredACT):
    def __init__(self,bundle=None,actor_root=None,verify=False):
        super().__init__(bundle or SIBLINGS/'Genie02-ACT-Spatial',actor_root or SIBLINGS/'Genie02-ACT-CPU')
        self.verify=verify
    def reset(self):
        super().reset();self.tracker=Preview()
    @torch.inference_mode()
    def predict(self,images,qpos):
        if images.dtype!=np.uint8 or images.shape!=(3,224,224,3):raise ValueError('expected 3x224x224 RGB triplet in uint8')
        if qpos.shape!=(16,)or not np.isfinite(qpos).all():raise ValueError('invalid position input')
        actual=np.asarray(qpos,dtype='f8')
        q=self.offset.correct_state(actual)
        if self.offset.seeing(q):
            x=torch.from_numpy(images[:1]).permute(0,3,1,2).float()/255.
            p=self.s(x,torch.zeros(1,dtype=torch.long),valid('cpu')[:1]).float().softmax(1)
            self.offset.observe(images[0],p[0,1].numpy())
        block,_=self.act.predict(images,q)
        diag=self.tracker.measure(actual,self.act.state.numpy(),self.offset)
        if self.verify:
            ref=readout(self.act.model,q,self.act.state,0.)
            if np.max(abs(block-ref))>.00012:raise ValueError('one-interval replay mismatch')
        gain=alignment_weight(self.offset)
        diag['cross_weight']=gain
        if diag['blend']>0. or gain>0.:
            block=readout(self.act.model,q,self.act.state,diag['blend'],gain)
        out,stats=self.offset.command(block.astype('f8'))
        stats['preview']=diag
        return out,stats

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--spatial',type=Path)
    p.add_argument('--cpu',type=Path)
    p.add_argument('--clip',type=Path)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3)
    model=CrossTrackACT(args.spatial,args.cpu,args.verify)
    clip=np.load(args.clip or (args.cpu or SIBLINGS/'Genie02-ACT-CPU')/'sensor_clip.npz',allow_pickle=False)
    x=clip['rgb'];q=clip['qpos']
    values=[]
    for i in range(len(q)):
        y,diag=model.predict(x[i],q[i])
        assert y.shape==(50,16)
        values.append(diag['preview']['blend'])
    print('Recorded observations:',len(q),'longer predictions:',np.count_nonzero(values),'first indices:',np.flatnonzero(values)[:12])
    print('No simulator or robot actuation.')
