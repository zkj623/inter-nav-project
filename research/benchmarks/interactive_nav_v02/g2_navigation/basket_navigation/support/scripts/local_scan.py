"""Local re-identification from a start panorama, ingress replay or retrospective subset.
Data are batched for compute only. Distinct tasks never share cluster membership or votes.
"""
from pathlib import Path
from functools import lru_cache
import os,sys,json,math,types,gc,shutil,hashlib,time
import numpy as np
from local_cut import read,save,decide,sha,maps,ROOT,LIB,R
from perception import foreground,templates,infer_cluster
from sixd import refine
from range_fine import verify,read_cam

def selections(mode,sid):
    if mode=='pano':
        d=R/'capture_pano01'/sid
        ref=read(d/'survey.json')
        assert sha(d/'survey.json')==sha(R/'start_pano01'/(sid+'.json'))
        for tid,frames in ref['groups'].items():
            assert all(ref['sites'][int(k[1:])]['task']==tid for k in frames)
            yield tid,d,frames
    elif mode=='ingress':
        d=R/'capture_mast01'/sid
        tid={'S02':'S02-T07','S05':'S05-T02'}[sid]
        assert sha(d/'survey.json')==sha(R/'mast01'/(sid+'.json'))
        yield tid,d,[f.stem for f in sorted(d.glob('v??.npz'))]
    elif mode=='reachable':
        # Diagnostic only. Component membership came from the reference evaluator.
        d=R/'capture_blind10'/sid
        for job in read(R/'access76'/(sid+'.json'))['rows']:
            if job['mode']=='full24':
                yield job['task'],d,['v%02d'%int(i) for i in job['station_indices'].split('|') if i]
    else:raise ValueError(mode)
def geometry(dataset,grid,bank):
    arr=sorted(dataset.glob('v??.npz'));proposals=[];poses=[];report=[]
    cams={}
    @lru_cache(1)
    def dense(i):return read_cam(arr[i],stride=1)
    cams['full']=dense
    for j,c in enumerate(foreground(dataset,grid)):
        fit=infer_cluster(c,bank)
        views={'v%02d'%k:dict(box=v['box'],pixels=v['n']) for k,v in c['frames'].items()}
        strong=fit['fit_m']<.006 and fit['size_error_m']<.12 and len(views)>=2
        h=refine(c['points'],fit['asset'],fit)
        checks=[];pick=None;good=False
        if strong:
            for i in c['frames']:
                if i not in cams:cams[i]=read_cam(arr[i])
            for cand in [h['primary'],*h['alternatives']]:
                checks.append(verify(c,fit['asset'],cand['T_world_object'],cams))
            pick=min(range(len(checks)),key=lambda k:checks[k]['violation_fraction']+1.-checks[k]['coverage'])
            good=checks[pick]['consistent']
            # The adopted pose also has to explain the depth; inconsistent
            # primary hypotheses cannot borrow confidence from another pose.
            if pick and not checks[0]['consistent'] and good:
                other=h['alternatives'][pick-1];h['alternatives'][pick-1]=h['primary'];h['primary']=other
        proposals.append(dict(multi=fit,views=views,accepted=bool(good)))
        poses.append(dict(cluster=j,asset=fit['asset'],accepted=bool(good),**h))
        report.append(dict(cluster=j,views=len(views),initial_ok=bool(strong),accepted=bool(good),checks=checks,best=pick))
    return proposals,poses,report

def bind(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():os.link(src.resolve(),dst)
    assert sha(dst)==sha(src)
def prepare(dest,mode,sids):
    bank=templates(LIB,Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    dest.mkdir(parents=True,exist_ok=True)
    for sid in sids:
        summary=dest/'index'/(sid+'.json')
        if summary.is_file():
            assert read(summary)['mode']==mode
            continue
        groups=[]
        for tid,origin,files in selections(mode,sid):
            assert (origin/'complete.json').is_file()
            source=dict(mode=mode,scene=sid,capture=origin.parent.name,selected=files,inputs={})
            if len(files):
                packet=dest/'frames'/tid
                for j,key in enumerate(files):
                    for ext in ['.jpg','.npz']:
                        src=origin/(key+ext);entry='v%02d'%j+ext
                        bind(src,packet/entry)
                        source['inputs'][entry]=sha(src)
                save(packet/'complete.json',source)
                grid=ROOT/'env/priors'/(sid+'.npz')
                bind(grid,dest/'env/priors'/(tid+'.npz'))
                fn=tid+'.json'
                if not (dest/'range'/fn).is_file():
                    p,g,v=geometry(packet,grid,bank)
                    save(dest/'geo'/fn,p);save(dest/'sixd'/fn,g);save(dest/'range'/fn,v)
                    print(tid,len(files),'frames',len(p),'clusters',sum(z['accepted'] for z in p),'kept',flush=True)
                else:
                    assert len(read(dest/'range'/fn))==len(read(dest/'geo'/fn))
            groups.append(dict(task=tid,**source))
        save(summary,dict(mode=mode,groups=groups))
def infer(dest,gpu,sids):
    import torch
    import dino,clip_crops,fuse,visual_reference as img
    assert torch.cuda.mem_get_info(gpu)[0]>7.5*2**30
    pool=[v for sid in sids for v in read(dest/'index'/(sid+'.json'))['groups']]
    packets=[v['task'] for v in pool if v['selected']]
    assert len(set(packets))==len(packets)
    frames=dest/'frames';geo=dest/'geo'
    dino.run(types.SimpleNamespace(gpu=gpu,scenes=packets,dataset=frames,out=dest/'dino'))
    gc.collect();torch.cuda.empty_cache()
    clip_crops.run(frames,geo,dest/'clip',gpu,packets)
    gc.collect();torch.cuda.empty_cache()
    img.ROOT=dest
    img.extract(frames,geo,dest/'features',gpu,packets)
    img.zero(dest/'features',dest/'foreground',packets)
    fuse.compose(geo,dest/'dino',dest/'clip',dest/'sixd',dest/'fusion',packets)
    for v in pool:
        task=v['task'];name=task+'.json'
        if v['selected']:
            det=read(dest/'dino'/name)
            assert len(det)==len(v['selected']) and all(z['image_sha256']==v['inputs'][k+'.jpg'] for k,z in det.items())
            p=read(dest/'fusion'/name);fg=read(dest/'foreground'/name)['pred']
        else:p=[];fg=[]
        q=decide(task,p,fg,v)
        save(dest/'cuts'/name,q)
        print('CUT',task,len(p),q['geometric_roster'],q['necessary_candidates'],flush=True)
    save(dest/'done'/('_'.join(sids)+'.json'),dict(selected=sids,n=len(pool),physical_execution_authorized=False))
if __name__=='__main__':
    func=sys.argv[1];dest=Path(sys.argv[2]).absolute()
    assert dest.is_relative_to(R)
    if func=='prepare':prepare(dest,sys.argv[3],sys.argv[4:])
    elif func=='infer':infer(dest,int(sys.argv[3]),sys.argv[4:])
    else:raise ValueError(func)
