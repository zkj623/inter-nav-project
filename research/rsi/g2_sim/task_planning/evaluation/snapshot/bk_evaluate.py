"""Score the anonymous tracks, hand anchors and alternatives of frozen basket runs.
No truth is used until all scene queries and paths passed a binding check.
"""
from pathlib import Path
import math,os,csv,sys,json,itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import Counter
from v1_release import ROOT,R,MODEL,V as PREVIOUS,read,sha,emit,table
from bk_source import C,B,V,D,MAN
from bk_review import Review
from perception import rotation
import v1_gridcheck as grid
def require_proposals(sid,tag):
    src=R/('bkid'+sid+tag);paths=R/('bkpath'+sid+tag)
    sense=read(src/'summary.json');plans=read(paths/'summary.json');m=read(R/'bkinput01/summary.json')
    assert m['commit']==sense['release']==C and plans['scene']==sense['scene']==sid
    assert sense['request']==m['requests'][sid]==sha(R/'bkinput01/requests'/(sid+'.json'))
    assert plans['source']==src.name and plans['source_hash']==sha(src/'summary.json')
    assert sense['observations']==sha(R/sense['source']/'complete.json')
    assert plans['policy']=='first' and plans['obs']==sense['measured'].get(sense['first'])
    assert plans['rows']==sha(paths/'tasks.csv') and len(plans['decisions'])==20
    assert all(sha(paths/j)==h for j,h in plans['decisions'].items())
    assert all(sha(src/(j+'.json'))==h for j,h in sense['measured'].items())
    assert m['seed']==sense['seed']==sha(B/'basket_test/grasp_seed.json')
    assert all(not f['physical_execution_authorized'] for f in [plans,sense])
    return dict(instances=sha(src/'summary.json'),proposals=sha(paths/'summary.json'),observations=sense['observations'])
def align(e,f):
    keys=sorted(f['tracks']);actors=[v['instance_id']for v in e.obj];matched={}
    if keys:
        d=np.array([[math.dist(f['tracks'][k]['xy'],v['position_m'][:2])for v in e.obj]for k in keys])
        for i,j in zip(*linear_sum_assignment(np.where(d<=.08,d,1.e4))):
            if d[i,j]<=.08:matched[keys[i]]=actors[j]
    return matched
def metrics(u,r,anchors):
    truth=np.array(r['position_m']);deg=r['yaw_deg']
    def ang(x):return abs((x-deg+180.)%360.-180.)
    expected=anchors@rotation(deg).T+truth
    out={}
    def score(which,p,a):
        p=np.asarray(p);yaw=ang(a)
        hand=anchors@rotation(a).T+p
        ordered=np.linalg.norm(hand-expected,axis=1).max()*1000.
        pair=min(ordered,np.linalg.norm(hand-expected[::-1],axis=1).max()*1000.)
        out.update({which+k:v for k,v in dict(xy_mm=math.dist(p[:2],truth[:2])*1000.,z_mm=(p[2]-truth[2])*1000.,xyz_mm=math.dist(p,truth)*1000.,yaw_deg=yaw,axis_deg=min(yaw,180.-yaw),fixed_mm=ordered,pair_mm=pair).items()})
        return hand
    score('before_',u['fixed']['xyz_m'],u['fixed']['baseline_deg'])
    a=score('',u['xyz_m'],u['yaw'])
    assert np.allclose(a,u['anchors_world_m'][0],atol=1.e-6)
    out.update(ordered=int(u['status']=='ordered_review'),pair=int(u['status']!='rescan'),contains5=int(min(map(ang,u['headings']))<=5.),false_ordered=int(u['status']=='ordered_review'and out['fixed_mm']>25.),false_pair=int(u['status']!='rescan'and out['pair_mm']>25.),yaw5=int(out['yaw_deg']<=5.),axis5=int(out['axis_deg']<=5.),hits_ordered=int(out['fixed_mm']<=25.),hits_pair=int(out['pair_mm']<=25.))
    return out
def sense_score(sid,tag,e,poses,prefixes):
    src=R/('bkid'+sid+tag);idx=read(src/'summary.json')
    anchor=np.stack([np.asarray(read(B/'basket_test/grasp_seed.json')['plan']['candidate'][k]['pose'])[:3,3] for k in ('left','right')])
    assert np.array_equal(anchor,idx['anchors_local_m'])
    prior={};previous={};first=None
    for name in sorted(idx['measured']):
        x=read(src/(name+'.json'));t=x['tracks'];b=align(e,x)
        changes=sum(prior[k]!=a for k,a in b.items()if k in prior)
        renames=sum(previous[a]!=k for k,a in b.items()if a in previous)
        prior.update(b);previous.update({a:k for k,a in b.items()})
        is_first=name==idx['first'];frame=x['frames']
        if is_first:first=x,b
        assert not x['physical_execution_authorized']
        local=[]
        for k,actor in b.items():
            u=t[k];r=e.obj[e.by_key[actor]]
            assert r['asset_id']==u['asset']=='basket_woven'and not u['physical_execution_authorized']
            q=u['measurement']
            z=dict(scene=sid,policy=tag,frames=frame,selected=int(is_first),track=k,actor=actor,views=q['seen'],evidence='|'.join(q['sources']),rgb=int('cad_multiview'not in q['sources']),points=q['points'],fit_mm=q['fit_mm'],heads=len(u['headings']),ordered_span=u['ordered_spread_mm'],pair_span=u['pair_spread_mm'],status=u['status'],**metrics(u,r,anchor))
            local.append(z);poses.append(z)
        prefixes.append(dict(scene=sid,policy=tag,frames=frame,selected=int(is_first),complete=int(x['complete']),tracks=len(t),mapped=len(b),miss=3-len(b),extra=len(t)-len(b),unexpected=len(x['unknown_accepted']),conflicts=len(x['uncertain_associations']),switched=changes,renamed=renames,rgb=sum(u['rgb']for u in local),ordered=sum(u['ordered']for u in local),pairs=sum(u['pair']for u in local),wrong=sum(u['false_ordered']for u in local)))
    return first if first else (None,{})
def target_score(e,plans,choice,tag,rows):
    sid=e.sid
    obs,match=choice
    good=obs and len(match)==3
    test=Review(e,obs['tracks'],match)if good else None
    def names(items):return [match.get(k,'?')for k in items]
    def ids(s):return sorted(e.obj[i]['instance_id']for i in s)
    for a in e.meta['tasks']:
        tid=a['id'];ref=a.get('optimistic_relocation_subset') or []
        n=a['minimum_relocations_in_optimistic_model'];assert len(ref)==n
        for mode in ['nominal','robust']:
            path=plans/mode/(tid+'.json')
            q=read(path);b=q['plan'];sets=q['sets']
            assert q['task']==tid and not q['physical_execution_authorized']
            assert (q['next_step']=='rescan')==(obs is None)
            if b:assert test and not b['authorized']
            actual=[v['key'] for v in b['stages']]if b else []
            assert (not b or any(sorted(x)==sorted(actual)for x in sets['guard']))
            requested=ids(ref)
            record=dict(scene=sid,task=tid,policy=tag,mode=mode,frames=obs['frames']if obs else 0,reference_n=n,reference='|'.join(requested),match_complete=int(bool(good)),status=q['next_step'],issued=int(bool(b)),moved_n=len(actual)if b else None,local='|'.join(actual),moved='|'.join(names(actual)),same_set=int(bool(b)and sorted(names(actual))==requested),loaded_m=b and b['coupled_m'],whole_m=b and b['whole_base_m'])
            for geom in ('optimistic','nominal','guard'):
                choices=sets[geom];selected=choices[0]if choices else None
                exact=bool(choices and sorted(names(selected))==requested)
                record.update({geom+'_'+k:v for k,v in dict(options=len(choices),n=len(selected)if choices else None,count_agree=int(bool(choices)and len(selected)==n),exact=int(exact),covered=int(any(sorted(names(z))==requested for z in choices)),first='|'.join(names(selected)) if choices else '').items()})
            for case in ['perceived','actual','band']:
                r=test.validate(q,a,case)if b else dict(ok=0,flags='',steps=0)
                record.update({case+'_'+k:v for k,v in r.items()})
            rows.append(record)
def reduce_rows(records,poses,prefixes,tags):
    out=[];summary=[]
    for tag in tags:
        z=[r for r in prefixes if r['policy']==tag]
        scenes=sorted(set(x['scene']for x in z))
        for frame in (6,12,24,36,0):
            def active(x):return x['policy']==tag and (x['frames']==frame if frame else x['selected']==1)
            v=[r for r in poses if active(r)];p=[r for r in z if active(r)]
            row=dict(policy=tag,frame=frame,rooms=len(scenes),accepted=sum(x['complete']for x in p),available=3*len(scenes),observed=sum(x['tracks']for x in p),hits=len(v),extra=sum(x['extra']for x in p),switches=sum(x['switched']for x in p),renames=sum(x['renamed']for x in p),rgb=sum(x['rgb']for x in v),views=sum(x['frames']for x in p),charged_views=sum(x['frames']for x in p)+(len(scenes)-len(p))*36)
            for k in ['ordered','pair','contains5','false_ordered','false_pair','yaw5','axis5','hits_ordered','hits_pair']:row[k]=sum(a[k]for a in v)
            for k in ['xy_mm','xyz_mm','yaw_deg','axis_deg','fixed_mm','pair_mm']:
                for f in ('before_',''):
                    a=[b[f+k]for b in v]
                    for q in (.5,.95,1.):row[f+k+'_p'+str(int(q*100))]=float(np.quantile(a,q))if a else None
                    lim=5. if 'deg'in k else 25.
                    row[f+k+'_ok']=sum(int(y<=lim)for y in a)
            out.append(row)
        for mode in ('nominal','robust'):
            for part in ['all','pure','interaction','single','multiple']:
                t=[r for r in records if r['policy']==tag and r['mode']==mode and {'all':True,'pure':r['reference_n']==0,'interaction':r['reference_n']>0,'single':r['reference_n']==1,'multiple':r['reference_n']>1}[part]]
                w=dict(policy=tag,mode=mode,part=part,n=len(t))
                for k in ['match_complete','issued','same_set','optimistic_count_agree','optimistic_exact','optimistic_covered','nominal_exact','guard_exact','perceived_ok','actual_ok','band_ok']:w[k]=sum(a[k]for a in t)
                w['actions']=sum(a['moved_n']for a in t if a['band_ok'])
                for k in ['rescan','hold_static','seek_other_dock']:w[k]=sum(a['status']==k for a in t)
                summary.append(w)
    return out,summary
def main(dst,policies,sids):
    tags=list(policies)
    assert __debug__ and dst.parent==R and not dst.exists()and len(set(tags))==len(tags)
    assert all(k in 'abcdefghij'for k in tags)and len(set(sids))==len(sids)
    assert sids and all(t in ['S%02d'%i for i in range(1,11)]for t in sids)
    # All proposal hashes before any evaluation input is opened.
    bound={sid+tag:require_proposals(sid,tag)for sid in sids for tag in tags}
    cfg=read(D/'v1-test-inputs.json')
    grid.V=V
    records=[];poses=[];prefixes=[];changed=[];maps=[]
    for sid in sids:
        assert sha(V/sid/'episodes.json')==cfg[sid]['episodes.json']
        e=grid.reconstructed(sid)
        old=read(PREVIOUS/sid/'episodes.json')
        stats=grid.masks(e)
        maps.append(dict(scene=sid,map=sha(V/sid/'evaluation_grid.npz'),**stats))
        for u,v in zip(old['tasks'],e.meta['tasks']):
            assert u['id']==v['id']
            before=u.get('optimistic_relocation_subset');after=v.get('optimistic_relocation_subset')
            changed.append(dict(scene=sid,task=u['id'],original='absent'if before is None else str(before),basket='absent'if after is None else str(after),different_field=int(before!=after),different_set=int(set(before or [])!=set(after or []))))
        for tag in tags:
            x=sense_score(sid,tag,e,poses,prefixes)
            target_score(e,R/('bkpath'+sid+tag),x,tag,records)
            print('CHECKED',sid,tag,len(x[1]),len(records),flush=True)
    by_pose,by_task=reduce_rows(records,poses,prefixes,tags)
    assert len(records)==20*len(sids)*len(tags) and len(prefixes)==4*len(sids)*len(tags)
    dst.mkdir()
    for k,items in [('tracks',poses),('prefixes',prefixes),('tasks',records),('policy',by_pose),('routes',by_task),('changes',changed),('maps',maps)]:
        if items:table(dst/(k+'.csv'),items)
    emit(dst/'summary.json',dict(commit=C,manifest=sha(MAN),inputs=bound,tags=tags,scenes=sids,code=sha(Path(__file__)),independent=sha(ROOT/'scripts/bk_review.py'),geometry=sha(ROOT/'scripts/v1_relay_check.py'),outputs={p.name:sha(p)for p in dst.iterdir()},field_changes=sum(t['different_field']for t in changed),changed_subsets=sum(t['different_set']for t in changed),observations=by_pose,plans=by_task,physical_execution_authorized=False,scope='Reference overlay authored heights before settling. 3 known baskets per room. Anonymous tracks paired with reference IDs only after freezing all decisions using one-to-one assignment within 8 cm. Frame 0 means first admitted prefix. 36 views charged for a deferred room. Prefixes are nested repeats. Raw yaw, 180 degree axis, ordered and exchangeable two-hand points at 25 mm are separate metrics. A 27-pose union around each release is used for band. Initial errors propagate through translation. No physical travel or full grasp success implied. A match to the optimistic set is descriptive only, since the planner has no designated parking poses.'))
    print('POSE',[(r['policy'],r['accepted'],r['charged_views'],r['hits'],r['yaw5'],r['axis5'],r['false_ordered'])for r in by_pose if r['frame']==0],flush=True)
    print('PLANS',[(q['policy'],q['mode'],q['n'],q['issued'],q['actual_ok'],q['band_ok'])for q in by_task if q['part']=='interaction'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
