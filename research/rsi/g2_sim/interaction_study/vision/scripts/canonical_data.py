"""Source-domain feature extraction, CPU capable. No read access to test samples is needed."""
from vcommon import *
import torch
from canonical import *
from vis import randomize
def main():
    cv='cpu'
    torch.manual_seed(512);torch.set_num_threads(5)
    store=V/'assets/canonical'
    store.mkdir(exist_ok=True)
    seg=Segmenter()
    seg.load_state_dict(torch.load(V/'models/seg01/seg3200.pt',map_location=cv,weights_only=True)['model'])
    seg=seg.eval()
    act,normalize,ns=official()
    def controls():
        yield V/'assets/teacher/nominal.npz'
        yield from sorted((V/'assets/empty').glob('u??.npz'))
        for k in ['s02','s06']:yield V/f'assets/aux/{k}.npz'
    with torch.inference_mode():
        for path in controls():
            name=path.stem
            out=store/(name+'.pt')
            if out.is_file():continue
            a=np.load(path)
            assert a['split'].item()in ('source_teacher','empty_training_extra','training_render')
            aux=a['split'].item()=='training_render'
            data=torch.from_numpy(a['images']).permute(0,1,4,2,3)
            y=torch.tensor((a['q']-ns['qpos_mean'])/ns['qpos_std'],dtype=torch.float)
            mask=torch.from_numpy(a['seg'])
            tokens=[];features=[];preds=[];v=valid(cv)
            for i in range(0,len(data),10):
                x=data[i:i+10].float()/255.;b=len(x)
                feat=summary(x,seg)
                variants=[feat]
                for _ in range(2):
                    z=randomize(x.flatten(0,1),mask[i:i+10].flatten(0,1),v.repeat(b,1,1,1),strength=.18 if aux else 1.,background=not aux)
                    variants.append(summary(z.reshape_as(x),seg))
                features.append(torch.stack(variants,1))
                if not aux:
                    t,p=real_tokens(act,normalize,x)
                    assert t.shape[1:]==(3,512,7,7)
                    pred=decode(act,t,y[i:i+10],p)
                    if not i:
                        f=act(y[i:i+10],normalize(x),None,task_ids=torch.zeros(b,dtype=torch.long))[0]
                        assert (pred-f).abs().max()<2e-5,'ACT path mismatch'
                    tokens.append(t.flatten(1).half());preds.append(pred)
            entries=dict(inputs=torch.cat(features),state=y,source=sha(path))
            if not aux:entries.update(tokens=torch.cat(tokens),pred=torch.cat(preds),position=p.clone())
            tmp=out.with_suffix('.temp');torch.save(entries,tmp);tmp.rename(out)
            print('encoded',name,len(y),aux,flush=True)
if __name__=='__main__':main()
