"""Compare two seed placement policies at fixed observations and torque profile.
Only single removals selected by the observed guarded graph are considered.
Pose and collision candidates, not motion authorization.
"""
from pathlib import Path
import math,sys,os,itertools
from collections import Counter
import numpy as np
from v1_release import ROOT,R,read,sha,emit,table
import bk_geometry as direct
import bk_staged as staged
from bk_source import B,C
def run(src,paths,out):
    assert all(p.parent==R for p in (src,paths,out))and __debug__ and not out.exists()
    token=read(paths/'summary.json')
    assert sha(src/'summary.json')==token['source_hash']and token['policy']=='first'
    req,obs,base,wall,mesh,pose=staged.unpack(src,token['policy'])
    sid=req['scene'];assert token['scene']==sid
    basis=R/'bkseed02';seed=read(basis/'summary.json')
    assert seed['commit']==C and seed['origin']==sha(B/'basket_test/grasp_seed.json')
    assert sha(basis/'envelope.npz')==seed['files']['envelope.npz']
    assert sha(basis/'motion.json')==seed['files']['motion.json']
    with np.load(basis/'envelope.npz')as f:bank={k:f[k]for k in f}
    skill=read(B/'basket_test/grasp_seed.json')['plan']
    if obs:
        assert sha(pose)==token['obs']
        staged.setup();s=staged.scene(req,obs,base,mesh);g=s.origin
        eng=staged.Transfer(sid,s,obs['tracks'])
    stats=[];raw=[];saved={}
    out.mkdir()
    for t in req['tasks']:
        tid=t['id'];filename='robust/'+tid+'.json'
        assert token['decisions'][filename]==sha(paths/filename)
        choice=read(paths/filename)
        sets=choice['sets']['guard']
        scan=bool(sets and len(sets[0])==1)
        record=dict(task=tid,scene=sid,frames=token['frames'],status=choice['next_step'],n=len(sets[0])if sets else None,try_one=int(scan),guard_sets=len(sets))
        picks={}
        if scan:
            for key, in sets:
                v=obs['tracks'][key];assert v['pair_spread_mm']<=20. and v['status']!='rescan'
                i=next(j for j,a in enumerate(s.items)if a.key==key)
                occ,free=eng.context((),i)
                ctx=s,g,t,occ,free,bank,skill,2
                for which,flip in [('primary',0.),('opposite_hypothesis',180.)]:
                    heading=staged.head(v['yaw']-skill['object_yaw_deg']+flip)
                    for label,code in [('direct',direct),('bays',staged)]:
                        r,value=code.try_one(ctx,v,heading,which)
                        gate=next((f for f in ('initial','approach','near','reach','load','goal','turn','bay','tested','exits')if f in r and not r[f]),'candidate')
                        raw.append(dict(policy=label,gate=gate,found=int(value is not None),bay=r.get('bay'),**{k:a for k,a in r.items()if k!='bay'}))
                        if value is None:continue
                        x,layers=value
                        assert not x['physical_execution_authorized']and x['task']==tid and r['choice']>0.
                        picks.setdefault(label,[]).append(x)
        for label in ['direct','bays']:
            trials=picks.get(label,[])
            sel=min(trials,key=lambda v:(v['orientation']!='primary',v['distance_m']))if trials else None
            record.update({label+'_'+k:v for k,v in dict(n=len(trials),found=int(bool(sel)),key=sel and sel['key'],distance=sel and sel['distance_m'],direction=sel and sel['orientation']).items()})
            if sel:
                name=label+'/'+tid+'.json'
                emit(out/name,sel);saved[name]=sha(out/name)
        record.update(possible=int(bool(picks)),gain=int('bays'in picks and 'direct'not in picks),loss=int('bays'not in picks and 'direct'in picks))
        stats.append(record)
        print('BAYS',tid,int(scan),record['direct_found'],record['bays_found'],flush=True)
    table(out/'tasks.csv',stats)
    if raw:table(out/'options.csv',raw)
    counts={k:sum(x[k]for x in stats)for k in ('try_one','direct_found','bays_found','possible','gain','loss')}
    emit(out/'summary.json',dict(scene=sid,commit=C,code=sha(Path(__file__)),observations=sha(src/'summary.json'),plans=sha(paths/'summary.json'),seed=sha(basis/'summary.json'),engines=[sha(Path(f.__file__))for f in (direct,staged)],outputs=saved,files={q.name:sha(q)for q in out.glob('*.csv')},counts=counts,physical_execution_authorized=False,scope='Four height bands at 3 cm. Unified 39-mesh body posture library and actual orientation versus opposite side. Direct uses stowed approach and unfolds at pickup. Bays requires an expanded approach, allows a separate free unfolding site and a different refold location after release. Both search up to 1.65 m straight transfer. A 5 by 5 cell release mask and three headings (centre +/-7 degrees) are applied to departure geometry. Neither test is a full IK, tracking, collision, grasp or force guarantee.'))
    print('RESULT',sid,counts,flush=True)
if __name__=='__main__':run(*(Path(v).resolve()for v in sys.argv[1:4]))
