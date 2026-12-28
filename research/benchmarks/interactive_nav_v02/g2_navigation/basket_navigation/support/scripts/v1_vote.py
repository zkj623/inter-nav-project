"""Secondary review of object poses. No re-rendering, additional frames or labels.
Treat a repeated geometric rotation as unobservable for contact assignment.
"""
from pathlib import Path
import sys,os,json,math
import numpy as np
from v1_release import R,ROOT,read,sha,emit
def gap(a,b):return abs((a-b+180.)%360.-180.)
def make(q,mesh):
    assert q['asset']==mesh['asset'] and mesh['sha256']==q['mesh_hash'] and not q['physical_execution_authorized']
    keys='asset object_id mesh_hash confirmed used_views xyz_m primary_deg hypotheses decision'
    s={k:q[k] for k in keys.split()}
    vote=False;extra={}
    if q['decision']=='held_validation':
        folds=np.asarray(q['per_view_delta_mm'])
        x=np.asarray(q['candidate_shift_m'])
        fit=np.asarray(q['train_mm']);test=np.asarray(q['test_mm']);angles=np.asarray(q['angles'])
        j=int(fit.argmin())
        if len(folds)>=5 and j:
            # Re-evaluate the gain after removing any single validation view.
            # These are influence diagnostics, not independent fit folds.
            excluded=(folds.sum()-folds)/(len(folds)-1)
            voting=(folds>.04).sum()
            trust=bool(np.linalg.norm(x[:2])<.014 and abs(x[2])<.010)
            support=bool(voting>=math.ceil(2*len(folds)/3) and excluded.min()>.20 and np.quantile(folds,.5)>.20)
            vote=bool(trust and support and fit[0]-fit[j]>.25 and test[0]-test[j]>.25)
            extra=dict(voting_views=int(voting),min_drop_one_gain_mm=float(excluded.min()),support=support,trust=trust)
            if vote:
                assert abs(test[0]-test[j]-folds.mean())<1e-6 and gap(q['fit_deg'],angles[j])<1.e-6
                kept=[float(angles[j])]
                for k in np.argsort(fit+test):
                    if fit[k]<fit[j]+.28 or test[k]<test[j]+.28:
                        if all(gap(a,angles[k])>5 for a in kept):kept.append(float(angles[k]))
                s.update(xyz_m=(np.asarray(q['xyz_m'])+x).tolist(),primary_deg=kept[0],hypotheses=kept,decision='view_vote')
    if mesh['order']>1:
        # Do not designate a true yaw or a unique ordered wrist pair here.
        base=float(s['primary_deg'])
        power=[(base+j*mesh['period_deg'])%360. for j in range(mesh['order'])]
        pool=power[:]
        for a in s['hypotheses']:
            if all(gap(a,b)>5. for b in pool):pool.append(float(a))
        s.update(hypotheses=pool,decision='yaw_unobservable')
    s.update(order=mesh['order'],period_deg=mesh['period_deg'],unique_geometry=mesh['order']==1,baseline_deg=q['primary_deg'],baseline_alternatives=q['hypotheses'][1:],old_xyz_m=q['xyz_m'],changed=vote,diagnostic=extra,physical_execution_authorized=False)
    return s
def run(dst):
    assert __debug__ and not dst.exists() and dst.parent==R
    geom=R/'symmetry01/summary.json'
    a=read(geom)
    assert a['code']==sha(ROOT/'scripts/v1_symmetry.py')
    papers={}
    for f in sorted((R/'jointfit01').glob('S??/*.json')):
        job=read(f);sid=job['scene'];case=job['mode']
        assert job['code']==sha(ROOT/'scripts/v1_fit_joint.py') and f.parent.name==sid
        assert job['source']==sha(R/'v1yaw01'/sid/f.name)
        after={k:make(v,a['geometry'][v['asset']]) for k,v in job['records'].items()}
        p=dst/sid/f.name
        emit(p,dict(scene=sid,mode=case,source=sha(f),geometry=sha(geom),code=sha(Path(__file__)),records=after,physical_execution_authorized=False))
        papers[sid+'/'+f.name]=sha(p)
    assert len(papers)==40
    emit(dst/'complete.json',dict(predictions=papers,geometry=sha(geom),code=sha(Path(__file__)),physical_execution_authorized=False,scope='Same 40 image groups. Case clean uses the selected prefix, stressed cases use all 36 frames per room. Symmetric yaw labels are not identifiable from the mesh. Corrections use supported multi-view gains after excluding each view in turn. The fit remains shared.'))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
