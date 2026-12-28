"""Fit incomplete observations by expanding along the measured box axes.
Candidate identity is inferred from all available unlabelled CAD templates,
not the room inventory. The visibility and fit tests remain independent of
the initial bounding box, and include rays outside the proposal crop.
"""
from pathlib import Path
from collections import Counter
import os,sys,json,math,copy
import numpy as np
from local_cut import R,ROOT,read,sha,save
from perception import near_sample,envelope,rotation,robust_cost,foreground
from range_fine import verify,intersect
from sixd import refine,surface
from far_scan import camera
from long_depth import set_limit
from multistart import bank,probes
from scipy.spatial import cKDTree
def eligible(cluster):
    return len(cluster['frames'])>=2 and len(cluster['points'])>=350
def guesses(p,shapes):
    center,extent,theta=envelope(p)
    ex=rotation(theta)[:2,:2].T
    coarse=near_sample(p,390)
    candidates=[]
    for name,(_,tree,size) in shapes.items():
        ref=np.array([max(size[:2]),min(size[:2]),size[2]])
        delta=ref-extent
        if not (-.055<delta[2]<.04 and min(delta[:2])>=-.06 and max(delta[:2])<.28):continue
        if extent[0]<ref[0]*.56 or extent[1]<ref[1]*.32:continue
        missing=np.maximum(0,delta[:2])*.5
        origin=np.r_[center,np.clip(-delta[2],-.012,.05)]
        offsets=[(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]
        trials=[];tested=[]
        for idx in offsets:
            seed=origin.copy();seed[:2]+=(np.asarray(idx)*missing)@ex
            if any(np.linalg.norm(seed-x)<.008 for x in tested):continue
            tested.append(seed)
            for a in np.arange(0,360.,10.)+theta:
                d,_=tree.query((coarse-seed)@rotation(a),distance_upper_bound=.035)
                loss=float(np.mean(np.minimum(d,.035)))
                trials.append((loss,a,seed))
        trials.sort(key=lambda r:r[0]);best=[]
        for loss,a,x in trials:
            if any(abs((a-b+180)%360-180)<24 and np.linalg.norm(x-u)<.03 for _,b,u in best):continue
            best.append((loss,a,x))
            if len(best)==12:break
        if best and best[0][0]<.017:candidates.append((best[0][0],name,delta,best))
    return sorted(candidates,key=lambda x:x[0])
def admission(stat):
    return bool(stat['cost_m']<.006 and stat['primary']['support']>=.85 and stat['primary']['normal_world'][2]>math.cos(math.radians(10)) and abs(stat['primary']['xyz_m'][2])<.06 and stat['test']['consistent'] and stat['test']['views']>=2)
def test(p,cluster,model,shapes,starts,cams):
    tree=shapes[model][1]
    pts=near_sample(p,1700)
    rows=[]
    for i,(partial,a,x) in enumerate(starts):
        h=refine(p,model,dict(yaw=float(a),xyz=x),iterations=26)['primary']
        center=np.asarray(h['xyz_m'])
        error=tree.query((pts-center)@rotation(h['rpy_deg'][2]),distance_upper_bound=.05)[0]
        cost=robust_cost(error)
        check=verify(cluster,model,h['T_world_object'],cams)
        record=dict(index=i,start=x,angle=a,initial_m=partial,cost_m=cost,primary=h,test=check)
        rows.append(dict(record,passed=admission(record)))
    valid=[v for v in rows if v['passed']]
    win=min(valid or rows,key=lambda row:(row['test']['violation_fraction']+1-row['test']['coverage'],row['cost_m']))
    center=np.array(win['primary']['xyz_m'])
    spread=max([np.linalg.norm(np.subtract(v['primary']['xyz_m'],center)) for v in valid] or [0.])
    angle=[v['angle'] for v in valid]
    diverse=any(abs((a-b+180)%360-180)>=20 for a in angle for b in angle) or any(np.linalg.norm(a['start']-b['start'])>=.025 for a in valid for b in valid)
    return dict(asset=model,winner=win['index'],passed=len(valid),spread_m=spread,distinct=bool(diverse),accepted=bool(len(valid)>=2 and diverse and spread<.012),rows=rows)
def verify_other_views(model,h,files,old,cams):
    T=np.asarray(h['T_world_object']);cad=surface(model)
    counts=[]
    for j,f in enumerate(files):
        if j in old:continue
        if j in cams:eye,v,z=cams[j]
        else:eye,v,z=camera(f,stride=5)
        # The model center outside the 6m sensor sphere can still intersect a corner ray.
        depth=intersect(cad,T,eye,v)
        valid=np.isfinite(depth)&(depth>.18)
        conflict=int((valid&(depth<z-.02)).sum())
        support=int((valid&(np.abs(depth-z)<=.02)).sum())
        if support+conflict>=10:counts.append(dict(view=j,agree=support,disagree=conflict))
    return dict(visible=counts,stop=any(a['disagree']>.1*(a['agree']+a['disagree']) for a in counts))
def investigate(cluster,shapes,files,cams):
    for j in cluster['frames']:
        if j not in cams:cams[j]=camera(files[j])
    p=cluster['points'];candidates=guesses(p,shapes)
    proposed=[]
    for _,model,delta,starts in candidates:
        trial=test(p,cluster,model,shapes,starts,cams)
        win=trial['rows'][trial['winner']]
        if trial['accepted']:
            extra=verify_other_views(model,win['primary'],files,cluster['frames'],cams)
            trial.update(extra=extra,accepted=not extra['stop'])
        proposed.append(dict(**trial,extent_gap_m=delta))
    successes=[v for v in proposed if v['accepted']]
    return dict(models=proposed,chosen=successes[0]['asset'] if len(successes)==1 else None)
def inspect(src,dest):
    assert dest.parent==src.parent==R and not dest.is_dir()
    set_limit(6.)
    shapes=bank()
    grid=next((src/'geometry').glob('S??.npz'));sid=grid.stem
    dest.mkdir()
    stats={}
    for n in [36,24,12,6]:
        stream=sid+'_%02d'%n
        files=sorted((src/'frames'/stream).glob('v??.npz'));assert len(files)==n
        cams=probes(files,camera)
        clusters=foreground(src/'frames'/stream,grid)
        base=read(src/'geo'/(stream+'.json'))
        trials=[]
        for j,(v,c) in enumerate(zip(base,clusters,strict=True)):
            if v['accepted'] or not eligible(c):continue
            assert v['multi']['point_count']==len(c['points'])
            x=investigate(c,shapes,files,cams)
            trials.append(dict(cluster=j,**x))
            stats[stream+'-'+str(j)]=x['chosen']
            print('PARTIAL',stream,j,x['chosen'],len(x['models']),flush=True)
            for a in x['models']:
                w=a['rows'][a['winner']]
                print('CANDIDATE',a['asset'],a['passed'],round(a['spread_m']*1000,2),round(1e3*w['cost_m'],2),round(w['primary']['support'],3),round(w['test']['violation_fraction'],3),round(w['test']['coverage'],3),flush=True)
        save(dest/(stream+'.json'),dict(rows=trials,base=sha(src/'geo'/(stream+'.json')),images=sha(src/'frames'/stream/'complete.json'),projected=sha(grid),authorized=False))
    save(dest/'summary.json',dict(scene=sid,stats=stats,source=src.name,script=sha(Path(__file__)),physical_execution_authorized=False))
if __name__=='__main__':inspect(*(Path(x).resolve() for x in sys.argv[1:3]))
