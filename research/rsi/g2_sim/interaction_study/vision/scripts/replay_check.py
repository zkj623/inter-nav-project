"""Audit the observer using recorded sensor inputs. No physical rollouts or training are performed.
Recalculate the transformed visual state in order. Batch the ACT decoder in eval mode.
"""
from vcommon import *
import torch, h5py,cv2
from canonical import summary, decode, Segmenter
from audit_vision import frame
from observer_lead import Observer as Lookahead
from filter_net import Observer as Current
def infer(model,seg,pack,imgs,q,mode,policy,norm):
    with torch.no_grad():
        current=Current if mode=='filter' else Lookahead
        observer=current(model,seg,pack,'cpu')
        z=(summary(imgs[:1],seg)-pack['center'])/pack['scale']
        state=torch.cat([summary(x,seg)for x in imgs.split(12)])
        cond=(state-pack['center'])/pack['scale']
        qs=torch.as_tensor((q-norm['qpos_mean'])/norm['qpos_std'],dtype=torch.float32)
        preds={};posteriors={}
        for role in ['current','first','head_first','wrists_first','visual_only','no_visual']:
            obs=cond
            if role in ('first','head_first','wrists_first'):
                obs=cond.clone()
                if role=='first':obs[:]=cond[0:1]
                elif role=='head_first':obs[:,0]=z[0,0]
                else:obs[:,1:]=z[0,1:]
            observer.previous=None
            if role in ('visual_only','no_visual'):
                delta=(qs[:,None]-pack['state'])/pack['noise']
                proprio=-2.75*delta.square().clamp(max=16.).mean(-1)
                e=proprio if role=='no_visual'else observer.emission(obs,qs)-proprio
                belief=torch.stack([observer.update(v)for v in e])
            else:
                belief=observer.rollout(obs,qs)
            posteriors[role]=(belief@torch.arange(len(pack['prior']),dtype=torch.float32)).numpy()
            a=belief if mode=='filter' else belief@pack['transition']
            tok=((a@pack['codes'])@pack['basis']+pack['bias']).reshape(-1,3,512,7,7)
            net=torch.cat([decode(model,f,y,pack['position'])for f,y in zip(tok.split(12),qs.split(12))])
            preds[role]=net[:,:10].cpu().numpy()*norm['action_std']+norm['action_mean']
        # Check actor call order against the vectorized path on the original camera stream.
        observer.previous=None
        test=torch.cat([observer(imgs[t:t+1],qs[t:t+1])[0]for t in range(min(7,len(q)))])
        denorm=test[:,:10].cpu().numpy()*norm['action_std']+norm['action_mean']
        assert np.allclose(denorm,preds['current'][:len(test)],rtol=.0001,atol=.0003)
        return preds,posteriors
def measured(pred,limits,init):
    out=[];prev=init
    for x in pred.reshape(-1,16):
        a=np.clip(x,limits[:,0],limits[:,1])
        b=np.clip(a,prev-limits[:,2]/20.,prev+limits[:,2]/20.)
        out.append(b);prev=b
    return np.asarray(out)
def main(which):
    torch.set_num_threads(5)
    sys.path.insert(0,str(TR))
    from g2_kinematics import Kinematics
    k=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    model,_,norm=official()
    seg=Segmenter()
    seg.load_state_dict(torch.load(V/'models/seg01/seg3200.pt',map_location='cpu',weights_only=True)['model']);seg.eval()
    pack=torch.load(V/'models/observer/encoder.pt',map_location='cpu',weights_only=True)
    result=V/'eval/reinfer'
    result.mkdir(exist_ok=True)
    for mode in which.split(','):
        assert mode in ('lead','filter')
        for tid in rooms:
            ok=[p for p in (V/'runs').glob(mode+'_'+tid.lower().replace('-','')+'_*')if (p/'audit.json').exists()]
            if not ok:continue
            assert len(ok)==1;folder=ok[0]
            dest=result/(folder.name+'.json')
            if dest.exists():continue
            rec=read(folder/'summary.json');path=folder/'trials'/rec['trial']
            with h5py.File(path/'episode.partial.hdf5','r')as h:
                indices=np.flatnonzero(h['rgb_present'][:])
                names=json.loads(h.attrs['joint_names'])
                limits=np.array([[k.by_name[v][o] for o in ('lower','upper','velocity')]for v in names])
                q=h['observations/qpos'][:][indices]
                act=h['action'][:]
                imgs=torch.as_tensor(np.stack([frame(h,j)for j in indices])).permute(0,1,4,2,3).float()/255.
            pred,posterior=infer(model,seg,pack,imgs,q,mode,None,norm)
            plain=pred['current']
            command=measured(plain,limits,q[0])[:len(act)]
            error=np.abs(command-act)
            test={key:dict(arm_mae=float(abs(val-plain)[:,:,:14].mean()),grip_mae=float(abs(val-plain)[:,:,14:].mean()),
                           final_hidden=float(posterior[key][-1]))for key,val in pred.items()}
            brief=dict(job=folder.name,mode=mode,task=tid,code=sha(Path(__file__)),queries=len(indices),
                         mae=float(error.mean()),p99=float(np.quantile(error,.99)),max_error=float(error.max()),counterfactuals=test)
            print(folder.name,'mae/max',brief['mae'],brief['max_error'],'frozen delta',test['first']['arm_mae'],flush=True)
            table(result/(folder.name+'.csv'),[dict(input_index=int(t),**{key:float(val[i])for key,val in posterior.items()})for i,t in enumerate(indices)])
            save(dest,brief)
if __name__=='__main__':main(sys.argv[1])
