"""Evaluate on previously held-out RGB frames offline. No checkpoint selection or updating here."""
from vcommon import *
from vis import valid,Segmenter,crop_or_segment
from policy_v1 import Controller
import torch,time
import torch.nn.functional as F
def measure(mode,force_cpu):
    cfg=read(V/'protocol'/(mode+'.json'))['params']
    torch.set_num_threads(3)
    device='cpu'if force_cpu else 'cuda'
    base,normalize,stats=official()
    base=base.to(device)
    modeview=cfg.get('variant','full') if mode!='raw' else 'full'
    student=copy.deepcopy(base) if cfg.get('adapter')else base
    if cfg.get('adapter'):
        blob=torch.load(V/cfg['adapter'],map_location='cpu',weights_only=True)
        student.backbones[0].load_state_dict(blob['backbone'])
        if 'input_proj'in blob:student.input_proj.load_state_dict(blob['input_proj'])
    seg=None
    if cfg.get('segmenter'):
        seg=Segmenter()
        seg.load_state_dict(torch.load(V/cfg['segmenter'],map_location='cpu',weights_only=True)['model'])
        seg=seg.to(device).eval()
    def call(net,imgs,qpos,method):
        imgs=torch.as_tensor(imgs,device=device).permute(0,1,4,2,3).float()/255.
        q=torch.as_tensor((qpos-stats['qpos_mean'])/stats['qpos_std'],device=device,dtype=torch.float)
        ids=torch.arange(3,device=device).repeat(len(q))
        z,m=crop_or_segment(imgs.flatten(0,1),method,ids,valid(device)[ids],seg)
        a=net(q,normalize(z.reshape_as(imgs)),None,task_ids=torch.zeros(len(q),dtype=torch.long,device=device))[0]
        return a[:,:10].cpu().numpy()*np.asarray(stats['action_std']),m.argmax(1).cpu().numpy().reshape(-1,3,112,112)if m is not None else None
    test=V/'assets/test'
    clean=np.load(V/'assets/teacher/nominal.npz')
    clean_im,clean_q=clean['images'],clean['q']
    output=[]
    with torch.no_grad():
        for tid in rooms:
            r=np.load(test/(tid[:3].lower()+'_open.npz'))
            frames=r['images'];q=r['q'];n=min(len(q),len(clean_q))
            assert r['split'].item()=='test_open'
            # Same commands were applied. Compare predictions for the same qpos input.
            assert np.max(abs(r['actions'][:n]-clean['actions'][:n]))<1e-5
            ids=np.arange(0,n,4)
            dev=abs(q[ids]-clean_q[ids]).max(axis=1)
            close=dev<.012
            assert len(ids)==40 and close.any()
            errors=[];dif=[];masks=[]
            for s in range(0,len(ids),8):
                part=ids[s:s+8]
                pred,mask=call(student,frames[part],q[part],modeview)
                reference,_=call(base,clean_im[part],q[part],'full')
                shuffled,_=call(student,frames[(part+50)%n],q[part],modeview)
                errors.append(abs(pred-reference))
                dif.append(abs(pred-shuffled))
                if mask is not None:masks.append(mask)
            err=np.concatenate(errors);sensitivity=np.concatenate(dif)
            record=dict(mode=mode,task=tid,frames=len(ids),arm_mae=err[:,:,:14].mean(),
                hand_mae=err[:,:,14:].mean(),first_arm=err[0,:,:14].mean(), matched_count=int(close.sum()),matched_arm=err[close,:,:14].mean(),max_state_difference=float(dev.max()),p95=np.quantile(err,.95),
                image_shuffle_delta_arm=sensitivity[:,:,:14].mean(),image_shuffle_delta_hand=sensitivity[:,:,14:].mean())
            if masks:
                gt=r['seg'][ids]
                mask=np.concatenate(masks)
                for label,name in [(1,'basket'),(2,'robot')]:
                    for j,cam in enumerate(cams):
                        a=(mask[:,j]==label);b=(gt[:,j]==label)
                        record[name+'_'+cam+'_iou']=int((a&b).sum())/max(1,int((a|b).sum()))
            output.append(record)
            print(mode,tid,len(ids),'arm,grip,visual_effect,head_IoU',*[round(float(record.get(key,-1)),4)for key in ('arm_mae','hand_mae','image_shuffle_delta_arm','basket_head_front_iou')],flush=True)
    table(V/'eval'/('off_'+mode+'.csv'),output)

if __name__=='__main__':
    import copy
    for mode in sys.argv[1].split(','):measure(mode,'--cpu'in sys.argv)
