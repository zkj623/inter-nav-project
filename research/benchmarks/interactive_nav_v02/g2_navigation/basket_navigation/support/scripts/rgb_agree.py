"""Two-view criterion, with an explicit third-read check after disagreement.
The model only gets raw RGB rectangles. The decision below has no asset roster,
class hints, task identity, ground-truth poses or plan results as arguments.
"""
from pathlib import Path
import os,sys,math,hashlib
from color_component import sha,read,save
def crops(root,entry):
    from PIL import Image
    import cv2,numpy as np
    def key(item):
        k,v=item;u,w,b,h=v['box']
        return (min(u,w,640-b,400-h)<5,-v['pixels'],int(k[1:]))
    photos=[];log=[]
    for k,v in sorted(entry['views'].items(),key=key):
        x,y,b,r=v['box'];a=.5*(x+b);z=.5*(y+r);side=max(b-x,r-y)
        if side<12:continue
        f=root/(k+'.jpg');rad=.69*side
        area=tuple(map(round,[a-rad,z-rad,a+rad,z+rad]))
        with Image.open(f) as im:
            assert im.size==(640,400)
            pixels=np.asarray(im.convert('RGB').crop(area))
        rgb=cv2.resize(pixels,(80,80),interpolation=cv2.INTER_AREA)
        photos.append(rgb.astype('f4').transpose(2,0,1)/255.)
        log.append(dict(frame=k,source=sha(f),pixels=hashlib.sha256(pixels.tobytes()).hexdigest(),box=area))
        if len(photos)==3:break
    return photos,log

def network_bank(folder):
    import torch
    from safetensors.torch import load_file
    from color_train import model
    info=read(folder/'protocol.json')
    torch.set_num_threads(2)
    nets=[]
    for it in info['models']:
        f=folder/it['file'];assert sha(f)==it['sha256']
        net=model(len(info['names']))
        net.load_state_dict(load_file(str(f)))
        nets.append(net.eval())
    assert len(nets)==2 and len(info['names'])==15
    return nets,info['names']
def decision(rows):
    assert len(rows)<=3
    if not rows:return dict(asset=None,used=0,eligible=False,via='no_reading',first_pair=None,review=None)
    def rate(sub):
        names=sorted(sub[0]['raw'])
        assert len(names)==15
        scores={name:sum(s['raw'][name] for s in sub)/len(sub) for name in names}
        assert all(math.isfinite(v) and v>=0 for v in scores.values()) and abs(sum(scores.values())-1.)<1.e-5
        a,b=sorted(scores,key=scores.get,reverse=True)[:2]
        gain=scores[a]-sum(s['blind'][a] for s in sub)/len(sub)
        return dict(top=a,confidence=scores[a],gap=scores[a]-scores[b],gain=gain)
    def passes(x):
        return bool(x['confidence']>=.70 and x['gap']>=.35 and x['gain']>=.10)
    each=[rate([v]) for v in rows]
    f=rate(rows[:2])
    passed=len(rows)>=2 and passes(f) and all(q['top']==f['top'] for q in each[:2])
    if passed or len(rows)<3:
        return dict(asset=f['top'],used=min(2,len(rows)),eligible=passed,via='pair' if passed else 'insufficient',first_pair=f,review=None)
    # Third view only when the first pair did not pass. The decision uses the
    # aggregate including the weak view; it cannot discard contradicting votes.
    e=rate(rows)
    support=[i for i,v in enumerate(each) if passes(v) and v['top']==e['top']]
    conflict=[i for i,v in enumerate(each) if v['top']!=e['top'] and v['confidence']>=.70]
    baseline=max([math.dist(rows[i]['eye'],rows[j]['eye']) for i in support for j in support] or [0.])
    passed=bool(passes(e) and len(support)>=2 and not conflict and baseline>=.30)
    return dict(asset=e['top'],used=3,eligible=passed,via='three' if passed else 'uncertain',first_pair=f,
        review=dict(**e,support=support,conflict=conflict,baseline_m=baseline))
def one(root,box,nets,names):
    import numpy as np,torch
    from color_rank import predict_one
    rgb,log=crops(root,box)
    for x,rec in zip(rgb,log,strict=True):
        with np.load(root/(rec['frame']+'.npz'),allow_pickle=False) as z:rec['eye']=z['eye'].tolist()
        with torch.inference_mode():
            p=predict_one(nets,torch.from_numpy(x[None,:,:,:]),names)
        rec.update(raw=p['ranking']['image']['scores'],blind=p['ranking']['hidden']['scores'])
    return dict(observations=log,**decision(log))
def infer(root,rows,nets,names):
    # Strip all object annotations before pixel selection.
    layout=[{'views':v['views']} for v in rows]
    return [one(root,x,nets,names) for x in layout]
def enrich(rows,fg,pred,source,model):
    from evidence import best_geometry
    proof=[]
    for j,(q,m,u) in enumerate(zip(rows,fg,pred,strict=True)):
        assert decision(u['observations'])=={k:v for k,v in u.items() if k!='observations'}
        prior=bool(q['accepted'] or q['rescan_reasons']==['no_rgb_corroboration'] and m['match'])
        request=bool(not prior and q['rescan_reasons']==['no_rgb_corroboration'])
        add=bool(request and u['eligible'] and u['asset']==q['multi']['asset'])
        vote=dict(cluster=j,prior=prior,request=request,via=u['via'],views=u['used'],asset=u['asset'],eligible=u['eligible'],additional=add,evidence_sha256=source,weights_sha256=model)
        proof.append(vote)
        if request:
            q['rgb']['color_review']=vote
            if add:
                assert best_geometry(q) and not q['auto_grasp_allowed'] and not q['accepted'] and not q['rgb']['corroboration']
                q.update(accepted=True,rescan_reasons=[])
                q['rgb']['corroboration']=['color_context_'+u['via']]
    return rows,proof
def memo(root,dest,images,scenes,fresh):
    folder=root/'models/color';model=sha(folder/'protocol.json')
    if fresh:nets,names=network_bank(folder)
    for sid in scenes:
        name=sid+'.json';r=dest/'fusion'/name
        rows=read(r);fg=read(dest/'foreground'/name)['pred']
        path=root/'features/consensus'/name
        if fresh:
            result=infer(images/sid,rows,nets,names)
            path=dest/'rgb_readings'/name
            save(path,dict(model=model,results=result))
        assert read(path)['model']==model
        pred=read(path)['results']
        for v in pred:
            for rec in v['observations']:assert sha(images/sid/(rec['frame']+'.jpg'))==rec['source']
        updated,votes=enrich(rows,fg,pred,sha(path),model)
        save(dest/'corroboration'/name,votes);save(r,updated)
        print('RGB consensus',sid,[(z['asset'],z['via']) for z in votes if z['additional']],flush=True)
def replay(folder,out,labels):
    from local_cut import R
    nets,names=network_bank(folder)
    model=sha(folder/'protocol.json')
    for label in labels:
        base=R/label;local=label.startswith('local_')
        image=base/'frames' if local else R/'rgbd02' if label=='final10' else R/('capture_'+label)
        dest=out/label;dest.mkdir(parents=True)
        n=0;extras=0;holds=0;records={}
        for path in sorted((base/'fusion').glob('S??-T??.json' if local else 'S??.json')):
            sid=path.stem;name=path.name
            rows=read(path)
            fg=read(base/'foreground'/name)['pred']
            pred=infer(image/sid,rows,nets,names)
            f=dest/'rgb_readings'/name
            save(f,dict(model=model,results=pred))
            rows,proof=enrich(rows,fg,pred,sha(f),model)
            save(dest/'corroboration'/name,proof)
            save(dest/'fusion'/name,rows)
            records[name]=sha(f)
            holds+=sum(z['request'] for z in proof)
            extras+=sum(z['additional'] for z in proof)
            n+=len(rows)
        save(dest/'complete.json',dict(method=label,weights=model,algorithm=sha(Path(__file__)),records=records,proposals=n,requests=holds,extra=extras))
        print('REVIEW',label,len(records),n,holds,extras,flush=True)
if __name__=='__main__':replay(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
