"""Reuse unchanged image evidence for an explicitly tested partial-box pose.

No identities are replaced from the task inventory. In the absence of a
unique, same-template match across the template bank, keep the prior hold.
"""
from pathlib import Path
import sys,copy
from local_cut import R,read,save,sha
from local_scan import bind
from v1_partial import admission
from multistart import update
import fuse,rgb_agree

def fit(trial,g,h,c):
    if not trial['chosen']:return 'no_unique_fit'
    j=trial['cluster'];m=g[j]['multi']
    assert not g[j]['accepted']
    if trial['chosen']!=m['asset']:return 'identity_disagreement'
    valid=[a for a in trial['models'] if a['accepted']]
    assert len(valid)==1
    u=valid[0]
    assert u['asset']==trial['chosen'] and not u['extra']['stop']
    assert u['distinct'] and u['spread_m']<.012 and u['passed']>=2
    records=u['rows'];assert u['passed']==sum(int(x['passed']) for x in records)
    assert all(bool(a['passed'])==bool(admission(a)) for a in records)
    rows=[dict(primary=a['primary'],accepted=a['passed'],upright_fit_m=a['cost_m'],check=a['test']) for a in records]
    update(None,j,g[j],h[j],c[j],dict(adopt=True,winner=u['winner'],eligible=u['passed'],rows=rows))
    m['recovery'].update(method='partial_extent',spread_m=u['spread_m'],max_view_test=u['extra'],tested=len(trial['models']))
    return 'fit'

def process(src,partial,dest):
    assert __debug__ and src.parent==partial.parent==dest.parent==R and not dest.exists()
    sealed=read(src/'complete.json');sid=sealed['scene'];data=read(partial/'summary.json')
    assert data['source']==src.name and data['scene']==sid and not sealed['physical_execution_authorized']
    evidence={};traces={}
    for s,v in sealed['streams'].items():
        fn=s+'.json';assert v==sha(src/'observed'/fn)
        rec=read(src/'frames'/s/'complete.json')
        for name in list(rec['inputs'])+['complete.json']:
            bind(src/'frames'/s/name,dest/'frames'/s/name)
        p=read(partial/fn)
        assert p['base']==sha(src/'geo'/fn) and p['images']==sha(dest/'frames'/s/'complete.json') and p['projected']==sha(src/'geometry'/(sid+'.npz'))
        g,h,c=[read(src/k/fn) for k in ['geo','sixd','range']]
        assert len(g)==len(h)==len(c)
        traces[s]={t['cluster']:fit(t,g,h,c) for t in p['rows']}
        assert len(traces[s])==len(p['rows'])
        for name,val in [('geo',g),('sixd',h),('range',c)]:save(dest/name/fn,val)
        fg=[];base=[]
        if g:
            fuse.compose(dest/'geo',src/'dino',src/'clip',dest/'sixd',dest/'fusion',[s])
            base=read(dest/'fusion'/fn);fg=read(src/'foreground'/fn)['pred']
        f=src/'color'/fn;pred=read(f);model=pred['model']
        view,votes=rgb_agree.enrich(base,fg,pred['results'],sha(f),model)
        old=read(src/'observed'/fn)['measurements']
        for j,(a,m,b) in enumerate(zip(view,fg,old,strict=True)):
            if not a['accepted'] and a['rescan_reasons']==['no_rgb_corroboration'] and m['match']:
                assert m['masked']['clip']==a['multi']['group']
                a.update(accepted=True,rescan_reasons=[])
                a['rgb']['corroboration'].append('masked_clip')
            assert not a['accepted'] or a['rgb']['corroboration']
            assert a['multi']['asset']==b['multi']['asset'] and all(a['rgb'][k]==b['rgb'][k] for k in ('dino','dino_votes','clip','clip_margin'))
            if traces[s].get(j)!='fit':assert a==b
            else:assert not b['accepted']
        save(dest/'observed'/fn,dict(measurements=view,foreground=fg,votes=votes,model=model,inputs=sha(dest/'frames'/s/'complete.json'),physical_execution_authorized=False))
        evidence[s]=sha(dest/'observed'/fn)
        print('COMPLETE',s,len(view),sum(x['accepted'] for x in old),sum(x['accepted'] for x in view),traces[s],flush=True)
    save(dest/'complete.json',dict(version='V1-RGBD-partial-3',scene=sid,camera=sealed['camera'],sealed=sealed['sealed'],streams=evidence,code=sha(Path(__file__)),control=sha(src/'complete.json'),study=sha(partial/'summary.json'),traces=traces,static=sealed['static'],background=sealed['background'],physical_execution_authorized=False,scope='Only rejected hypotheses with a unique consistent same-template fit can be reconsidered. Crops and RGB votes remain fixed. Requires static route guard.'))
if __name__=='__main__':process(*(Path(x).resolve() for x in sys.argv[1:4]))
