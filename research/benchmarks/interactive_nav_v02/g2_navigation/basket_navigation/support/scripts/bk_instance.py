"""Observed baskets get local track IDs. Never infer simulator handles
from class, scene order or episode metadata. Supports renewed observations.
"""
from pathlib import Path
import os,sys,json,math
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from v1_release import ROOT,R,read,sha,emit,table
from bk_source import B,C
from perception import rotation
from v1_yawprobe import solve as fixed
from v1_fit_joint import solve as joint
from v1_vote import make as vote
ASSET='basket_woven'
def plain(o):return json.loads(json.dumps(o,allow_nan=False,default=lambda q:q.tolist()))
def pairwise(pts):
    norm=lambda w:np.linalg.norm(w,axis=-1).max(axis=-1)*1000
    direct=norm(pts[:,None]-pts[None,:])
    reverse=norm(pts[:,None]-pts[None,:,::-1,:])
    return float(direct.max()),float(np.minimum(direct,reverse).max())
def bind(tracks,obs,radius=.08):
    """Linear sum assignment with a dedicated null edge per row and ambiguity checks."""
    keys=sorted(tracks);conflict=[];ids={};errors={}
    order=sorted(range(len(obs)),key=lambda j:tuple(obs[j]['xy']))
    if keys and obs:
        xy=np.array([tracks[k]['xy']for k in keys]);q=np.array([obs[j]['xy']for j in order])
        d=np.linalg.norm(xy[:,None]-q[None,:],axis=-1)
        cost=np.c_[np.where(d<=radius,d,1.e3),np.full((len(keys),len(keys)),radius+.005)]
        for i,j in zip(*linear_sum_assignment(cost)):
            if j>=len(obs):continue
            # Do not silently resolve a plausible many-to-one merge.
            if (d[:,j]<=radius).sum()!=1 or (d[i]<=radius).sum()!=1:
                conflict.append(keys[i]);continue
            ids[order[j]]=keys[i];errors[order[j]]=float(d[i,j])
    if conflict:return {},{},conflict
    extra=0
    for j in order:
        if j not in ids:
            extra+=1;ids[j]='B%02d'%(len(keys)+extra);errors[j]=None
    assert len(ids)==len(set(ids.values()))
    return ids,errors,conflict
def candidate(v,j):
    m=v['multi'];p=v['pose6d']['primary']
    assert v['accepted'] and v['rgb']['corroboration'] and m['asset']==ASSET and not v['auto_grasp_allowed']
    return dict(index=j,asset=m['asset'],group=m['group'],xy=m['xy'],yaw=m['yaw'],alternatives=list(m['other_yaws_deg']),seen=len(v['views']),views=sorted(v['views']),sixd=p,sources=v['rgb']['corroboration'],fit_mm=1000.*m['fit_m'],points=m['point_count'],recovered='recovery'in m)
def pose(key,q,cameras,mesh,anchors):
    a=plain(fixed(q,cameras));a.update(confirmed=True,object_id=key)
    b=plain(joint(key,a,cameras));z=plain(vote(b,mesh))
    pos=np.asarray(z['xyz_m'])
    heads=z['hypotheses']
    assert heads and heads[0]==z['primary_deg']
    handles=np.stack([anchors@rotation(t).T+pos for t in heads])
    direct,pair=pairwise(handles)
    ok=bool(len(z['used_views'])>=2 and q['fit_mm']<6. and q['sources'])
    status='rescan' if not ok or pair>20. else 'swap_only'if direct>20. else 'ordered_review'
    return dict(track=key,asset=q['asset'],xy=pos[:2].tolist(),xyz_m=pos.tolist(),yaw=float(heads[0]),headings=heads,sixd=q['sixd'],anchors_world_m=handles.tolist(),ordered_spread_mm=direct,pair_spread_mm=pair,status=status,fixed=a,joint=b,refined=z,measurement=q,physical_execution_authorized=False)
def run(src,out):
    assert __debug__ and out.parent==src.parent==R and not out.exists()
    meta=read(src/'complete.json');sid=meta['scene'];cfg=read(R/'bkinput01/summary.json')
    assert not meta['physical_execution_authorized'] and cfg['commit']==C
    cap=R/meta['camera']/sid
    assert read(cap/'complete.json')['release']==C[:8]
    assert cfg['sealed'][sid]==sha(cap/'survey.json')
    req=R/'bkinput01/requests'/(sid+'.json');assert sha(req)==cfg['requests'][sid]
    n=read(req)['instances'];assert n==3
    seed=B/'basket_test/grasp_seed.json';assert sha(seed)==cfg['seed']
    demo=read(seed)['plan']
    anchors=np.stack([np.array(demo['candidate'][k]['pose'])[:3,3]for k in ['left','right']])
    mesh=read(R/'symmetry01/summary.json')['geometry'][ASSET]
    assert mesh['sha256']==cfg['mesh']
    gallery={};report=[];observations=[];accepted=[];paths={};cams={}
    out.mkdir()
    for stream,sig in sorted(meta['streams'].items()):
        count=int(stream[-2:])
        assert stream==sid+'_%02d'%count
        f=src/'observed'/(stream+'.json');assert sha(f)==sig
        q=read(f);a=src/'frames'/stream/'complete.json';m=read(a)
        assert sha(a)==q['inputs'] and m['survey']==cfg['sealed'][sid] and len(m['selected'])==count
        base=q['measurements']
        obs=[candidate(y,j)for j,y in enumerate(base)if y['accepted']and y['multi']['asset']==ASSET]
        extras=[j for j,v in enumerate(base)if v['accepted']and v['multi']['asset']!=ASSET]
        ids,errors,conflict=bind(gallery,obs)
        records={}
        if not conflict:
            for j,x in enumerate(obs):
                key=ids[j]
                for name in x['views']:
                    img=cap/(name+'.npz')
                    assert name in m['selected']and sha(img)==m['inputs'][img.name]
                    if name not in cams:
                        with np.load(img)as r:cams[name]={k:r[k]for k in r}
                v=pose(key,x,cams,mesh,anchors)
                records[key]=v;gallery[key]=v
                observations.append(dict(scene=sid,frames=count,track=key,index=x['index'],sources='|'.join(x['sources']),views=x['seen'],support_pixels=x['points'],matched_m=errors[j],fit_mm=x['fit_mm'],heads=len(v['headings']),fixed_mm=v['ordered_spread_mm'],pair_mm=v['pair_spread_mm'],state=v['status']))
        # A complete prefix is defined without looking at any later frame.
        complete=len(records)==len(gallery)==n and not conflict and not extras and all(x['status']!='rescan'for x in records.values())
        if complete:accepted.append(stream)
        obsfile=out/(stream+'.json')
        emit(obsfile,dict(scene=sid,frames=count,tracks=records,pose_source=sig,indices=ids,unknown_accepted=extras,uncertain_associations=conflict,complete=complete,physical_execution_authorized=False))
        paths[stream]=sha(obsfile)
        report.append(dict(scene=sid,frames=count,clusters=len(base),rgb_baskets=len(obs),other=len(extras),class_lookup=int(len(obs)==1),tracks=len(records),cumulative=len(gallery),ordered=sum(v['status']=='ordered_review'for v in records.values()),unordered=sum(v['status']=='swap_only'for v in records.values()),ambiguous=len(conflict),complete=int(complete)))
        print('INSTANCE',sid,count,len(obs),len(extras),len(gallery),report[-1]['ordered'],report[-1]['unordered'],complete,flush=True)
    assert [z['frames']for z in report]==[6,12,24,36]
    table(out/'prefixes.csv',report)
    if observations:table(out/'observations.csv',observations)
    emit(out/'summary.json',dict(scene=sid,release=C,request=sha(req),source=src.name,observations=sha(src/'complete.json'),seed=sha(seed),anchors_local_m=anchors,measured=paths,first=accepted[0]if accepted else None,fit_code=[sha(ROOT/'scripts'/('v1_'+s+'.py'))for s in ('yawprobe','fit_joint','vote')],code=sha(Path(__file__)),physical_execution_authorized=False,scope='Calibrated virtual views on a stationary scene. Static association over nested view prefixes with an 8 cm Euclidean gate. Class lookup counts whether there is exactly one match for the old category key. Local IDs do not imply a simulator actor. Anchor locations use the test branch candidate poses. Released contacts, 3D motion and symmetry still need a separate check.'))
if __name__=='__main__':run(*(Path(x).resolve()for x in sys.argv[1:3]))
