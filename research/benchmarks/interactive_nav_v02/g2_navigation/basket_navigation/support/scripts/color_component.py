"""Use original RGB pixels to corroborate the identity of a stable object.
The category network receives the two RGB rectangles, no depth or silhouette.
Supports offline cached votes and new inference on CPU.
"""
from pathlib import Path
import json,hashlib
from evidence import best_geometry
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False))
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
        if len(photos)==2:break
    return photos,log
def validate(p,j,rec,file):
    assert p['cluster']==j and 0<=p['views']<=2
    ok=False;asset=None
    if p['views']:
        v=p['ranking']['image'];a=v['scores'];asset=v['top1']
        assert len(a)==15 and abs(sum(a.values())-1)<1e-5 and min(a.values())>=0
        first,second=sorted(a.values(),reverse=True)[:2]
        assert asset==p['asset'] and first==a[asset]==v['confidence'] and abs(first-second-v['margin'])<1e-6
        assert abs(first-p['ranking']['hidden']['scores'][asset]-p['image_contribution'])<1e-6
        assert len(v['view_top1'])==p['views'] and v['unanimous']==all(x==asset for x in v['view_top1'])
        ok=p['views']==2 and v['unanimous'] and first>=.7 and v['margin']>=.35 and p['image_contribution']>=.10
    assert p['eligible']==ok
    return dict(input='adapt76',asset=asset,views=p['views'],eligible=ok,agrees=bool(ok and asset==rec['multi']['asset']),sha256=sha(file))
def incorporate(here,dst,images,scenes,fresh):
    weights=here/'models/color'
    protocol=read(weights/'protocol.json')
    if fresh:
        import torch,numpy as np
        from safetensors.torch import load_file
        from color_train import model
        from color_rank import predict_one
        torch.set_num_threads(2)
        classifiers=[]
        for it in protocol['models']:
            file=weights/it['file']
            assert sha(file)==it['sha256']
            net=model(len(protocol['names']));net.load_state_dict(load_file(str(file)))
            classifiers.append(net.eval())
    for sid in scenes:
        name=sid+'.json'
        path=dst/'fusion'/name;rows=read(path);seg=read(dst/'foreground'/name)['pred']
        if fresh:
            file=dst/'color_predictions'/name
            table=[]
            for j,obj in enumerate(rows):
                rgb,record=crops(images/sid,obj)
                with torch.inference_mode():
                    u=predict_one(classifiers,torch.from_numpy(np.stack(rgb)),protocol['names']) if rgb else dict(views=0,eligible=False)
                table.append(dict(cluster=j,rectangles=record,**u))
            save(file,dict(models_sha256=sha(weights/'protocol.json'),pred=table))
        else:file=here/'features/color'/name
        info=read(file)
        assert info['models_sha256']==sha(weights/'protocol.json')
        proof=[]
        for j,(obj,m,p) in enumerate(zip(rows,seg,info['pred'],strict=True)):
            vote=validate(p,j,obj,file)
            prior=bool(obj['accepted'] or obj['rescan_reasons']==['no_rgb_corroboration'] and m['match'])
            request=bool(not prior and obj['rescan_reasons']==['no_rgb_corroboration'])
            proof.append(dict(cluster=j,source=sha(path),prior=prior,request=request,evidence=[vote],additional=bool(request and vote['agrees'])))
            if request:
                obj['rgb']['color_review']=proof[-1]
                if vote['agrees']:
                    assert best_geometry(obj) and not obj['accepted'] and not obj['rgb']['corroboration'] and not obj['auto_grasp_allowed']
                    obj.update(accepted=True,rescan_reasons=[])
                    obj['rgb']['corroboration']=['color_context']
        save(dst/'corroboration'/name,proof)
        save(path,rows)
        print('Color evidence',sid,[v['cluster'] for v in proof if v['additional']],flush=True)
