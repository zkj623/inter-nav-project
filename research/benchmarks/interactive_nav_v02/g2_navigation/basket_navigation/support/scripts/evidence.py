"""Use an external image bank only as confirmation of an already strong fit.
Handle unmatched clutter as blocked space. The planner never sees GT.
"""
from pathlib import Path
import os,sys,json,cv2,numpy as np
from scipy import ndimage as ndi
from planner import Instance,R
from contact_regions import read,propose
from pose_eval import write_csv
ROOT=Path(os.environ['ROOT'])
def best_geometry(a):
    return bool(a['accepted'] or set(a['rescan_reasons'])=={'no_rgb_corroboration'})
def enriched(sid,results,refdir,use):
    priors=ROOT/'env/priors'
    prior=read(priors/(sid+'.json'))
    with np.load(priors/(sid+'.npz')) as raw:base={k:raw[k] for k in raw}
    obs=read(results/'fusion'/(sid+'.json'))
    inst=read(refdir/(sid+'.json'));pred=inst['pred']
    assert len(obs)==len(pred) and sid not in inst['gallery']
    roster=prior['inventory'];reasons=[];ordered=[];objects=[];used=set()
    allowed=[];protected=[];extras=[]
    for r in roster:
        found=[i for i,a in enumerate(obs) if a['multi']['asset']==r['asset'] and best_geometry(a)]
        if len(found)!=1:
            reasons.append(('missing_or_unstable_' if not found else 'ambiguous_')+r['key']);continue
        i=found[0];a=obs[i];m=a['multi'];u=pred[i];used.add(i)
        assert u['cluster']==i
        visual=u.get('masked',{})
        a['rgb']['gallery_review']=dict(mode=use,source_scenes=inst['gallery'],predicted_asset=visual.get('top1'),similarity=visual.get('similarity'),margin=visual.get('margin'),eligible=bool(u.get('eligible',False)))
        if use=='foreground':
            a['rgb']['gallery_review'].update(masked_clip=visual.get('clip'),logit_gap=visual.get('logit_gap'),view_support=visual.get('view_support'))
            if not a['accepted'] and u['match']:
                assert a['rescan_reasons']==['no_rgb_corroboration'] and visual['clip']==m['group']
                a['accepted']=True;a['rgb']['corroboration'].append('masked_clip')
                a['rescan_reasons']=[];allowed.append(r['key'])
        if not a['accepted'] and use=='match' and u['match']:
            assert a['rescan_reasons']==['no_rgb_corroboration'] and visual['top1']==r['asset']
            a['accepted']=True;a['rgb']['corroboration'].append('opposite_layout_masked_clip_retrieval')
            a['rescan_reasons']=[];allowed.append(r['key'])
        if not a['accepted']:protected.append(r['key'])
        ordered.append(a);objects.append(Instance(r['key'],r['asset'],tuple(m['xy']),m['yaw'],tuple(r['park'])))
    # A leftover cluster is never reclassified as free space. Block the observed convex
    # footprint plus an extra 15 cm beyond a 36 cm center-space radius. This protects
    # measured returns, not the possible hidden part of a large unseen object.
    occ=np.zeros_like(base['nominal'],np.uint8)
    for i,a in enumerate(obs):
        if i in used:continue
        hull=np.asarray(pred[i]['boundary_xy'])
        if len(hull)<3:reasons.append('unbounded_clutter');continue
        uv=np.rint((hull-base['origin'])/R).astype('i4')
        cv2.fillConvexPoly(occ,uv,1)
        extras.append(dict(cluster=i,hull_xy_m=hull.tolist(),inflate_m=.51,movable=False,require_rescan=True))
    if extras:
        dist=ndi.distance_transform_edt(occ==0)*R
        closed=dist<=.51
        base['nominal'] &= ~closed
        base['blocked'] |= dist<=.15
        for obj in objects:
            x,y=np.rint((np.array(obj.park)-base['origin'])/R).astype(int)
            if dist[y,x]<=.51:reasons.append('unknown_at_park_'+obj.key)
    meta=dict(method=use,reference_scenes=inst['gallery'],newly_confirmed=allowed,protected=protected,clutter=extras,basis='Observed convex hull + 0.51 m for unassigned foreground. Unknown extent and support still require verification. Matching repeated asset appearances is not open-world recognition.')
    return prior,base,ordered,objects,reasons,meta
def run(results,refdir,out,foreground=None):
    from mission import compile_scene
    out.mkdir()
    for method in (['mask','match','foreground'] if foreground is not None else ['mask','match']):
        sub=out/method;sub.mkdir()
        for f in sorted((results/'fusion').glob('S??.json')):
            compile_scene(f.stem,results,sub,evidence=(foreground if method=='foreground' else refdir,method))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
