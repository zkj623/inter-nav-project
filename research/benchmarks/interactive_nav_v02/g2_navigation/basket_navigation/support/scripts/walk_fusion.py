"""Backproject only the recorded prefix. No evaluation labels or accessibility oracle."""
from local_scan import *
def prepare_walk(dest,mode,sids):
    assert mode in ('low','walk','paired')
    bank=templates(LIB,Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    dest.mkdir(parents=True,exist_ok=True)
    for sid in sids:
        summary=dest/'index'/(sid+'.json')
        if summary.is_file():
            assert read(summary)['mode']==mode
            continue
        groups=[]
        d=R/'walk_01'/sid;initial=R/'capture_pano01'/sid
        assert read(d/'complete.json')['scene']==sid
        report=read(d/'survey.json')
        p=read(initial/'survey.json')
        for tid,record in sorted(report['tasks'].items()):
            assert record['initial']==p['groups'][tid]
            extra=sum(record['groups'][:1 if mode=='low' else 3],[])
            assert len(extra)%5==0
            assert all(report['sites'][int(key[1:])]['task']==tid for key in extra)
            assert all(p['sites'][int(key[1:])]['task']==tid for key in record['initial'])
            if mode=='paired':
                # Match the 14-view stationary budget: 9 original, 5 at the last
                # requested station, or the same five low views if no motion.
                extra=extra[-5:]
            files=[(initial,key) for key in record['initial']]+[(d,key) for key in extra]
            source=dict(mode=mode,scene=sid,capture='walk_01',selected=[x.parent.name+'/'+k for x,k in files],inputs={},stations=0 if mode=='low' else record['stops'],proposal_sha256=sha(d/'survey.json'))
            packet=dest/'frames'/tid
            for j,(origin,key) in enumerate(files):
                assert record['input_hashes'][origin.parent.name+'/'+key]==sha(origin/(key+'.npz'))
                for ext in ['.jpg','.npz']:
                    src=origin/(key+ext);entry='v%02d'%j+ext
                    bind(src,packet/entry)
                    source['inputs'][entry]=sha(src)
            save(packet/'complete.json',source)
            grid=ROOT/'env/priors'/(sid+'.npz')
            bind(grid,dest/'env/priors'/(tid+'.npz'))
            fn=tid+'.json'
            if not (dest/'range'/fn).is_file():
                other=R/'local_walk01'
                if mode!='walk' and (other/'range'/fn).is_file() and source['inputs']==read(other/'frames'/tid/'complete.json')['inputs']:
                    for folder in ('geo','sixd','range'):bind(other/folder/fn,dest/folder/fn)
                else:
                    p0,g,v=geometry(packet,grid,bank)
                    save(dest/'geo'/fn,p0);save(dest/'sixd'/fn,g);save(dest/'range'/fn,v)
                print(tid,len(files),'frames',len(read(dest/'geo'/fn)),'clusters',sum(x['accepted'] for x in read(dest/'geo'/fn)),'kept',flush=True)
            else:
                assert len(read(dest/'range'/fn))==len(read(dest/'geo'/fn))
            groups.append(dict(task=tid,**source))
        assert len(groups)==10
        save(summary,dict(mode=mode,groups=groups))
def infer_walk(dest,gpu,sids):
    if dest.name!='local_walk01':
        for sid in sids:
            for row in read(dest/'index'/(sid+'.json'))['groups']:
                fn=row['task']+'.json'
                previous=read(R/'local_walk01/dino'/fn)
                lookup={v['image_sha256']:v for v in previous.values()}
                # Only cache an RGB detection when the JPEG hash matches.
                cached={Path(k).stem:lookup[h] for k,h in row['inputs'].items() if k.endswith('.jpg')}
                assert len(cached)==len(row['selected'])
                save(dest/'dino'/fn,cached)
    infer(dest,gpu,sids)
if __name__=='__main__':
    f=sys.argv[1];dest=Path(sys.argv[2]).absolute()
    assert dest.is_relative_to(R) and dest.name in ('local_low01','local_walk01','local_paired01')
    if f=='prepare':prepare_walk(dest,sys.argv[3],sys.argv[4:])
    elif f=='infer':infer_walk(dest,int(sys.argv[3]),sys.argv[4:])
    else:raise ValueError(f)
