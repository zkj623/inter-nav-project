"""Assess the stability of *proposed* paired contact regions. No motor commands.
Catalog coordinates are in its display frame. Undo display yaw before applying
the estimated world transform. Left/right interchange is a separate diagnostic.
"""
import json,os,itertools,sys,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from perception import rotation
from pose_eval import write_csv,periodic
from planner import screen_skill
ROOT=Path(os.environ['ROOT'])
def read(p):return json.loads(p.read_text())
@lru_cache(None)
def catalog():
    raw=read(Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    return {e['asset']:e for e in raw['objects'] if e['asset'] in raw['active_assets']}
def anchors(name):
    c=catalog()[name]
    assert 'rotated display frame' in c['object_axes']
    display=np.array([c['left_region_anchor_display_m'],c['right_region_anchor_display_m']])
    return display@rotation(c['display_yaw_deg'])
def apply(coords,T):return coords@T[:3,:3].T+T[:3,3]
def matrix(R,x):
    T=np.eye(4)
    T[:3,:3]=R;T[:3,3]=x
    return T
def both(a,b):
    return float(np.linalg.norm(a-b,axis=1).max()*1000)
def pair(a,b):
    return min(both(a,b),both(a,b[::-1]))
def dispersion(pairs):
    return dict(ordered_mm=max((both(u,v) for u,v in itertools.combinations(pairs,2)),default=0.),
                unordered_mm=max((pair(u,v) for u,v in itertools.combinations(pairs,2)),default=0.))
def transforms(ob):
    h=ob['pose6d']
    poses=[np.array(h['primary']['T_world_object'])]
    yaw=[h['primary']['rpy_deg'][2]]
    for q in h['alternatives']:
        if min(periodic(q['rpy_deg'][2],z,360.) for z in yaw)<5:continue
        poses.append(np.array(q['T_world_object']));yaw.append(q['rpy_deg'][2])
    for z in ob['multi'].get('other_yaws_deg',[]):
        if min(periodic(z,w,360.) for w in yaw)<5:continue
        M=matrix(rotation(z-yaw[0])@poses[0][:3,:3],poses[0][:3,3])
        poses.append(M);yaw.append(z)
    return poses
def propose(ob):
    name=ob['multi']['asset']
    template=catalog()[name]
    ab=anchors(name)
    mm=transforms(ob)
    rr=[apply(ab,m) for m in mm];spread=dispersion(rr)
    skill=screen_skill(name)
    available=name in read(ROOT/'results/sweeps01/library.json')['assets']
    reasons=list(ob['rescan_reasons'])
    if not available:reasons.append('missing_demonstration')
    if spread['unordered_mm']>25:reasons.append('contact_regions_ambiguous')
    elif spread['ordered_mm']>25:reasons.append('left_right_permutation_requires_check')
    if not ob['accepted']:next_task='reobserve_evidence'
    elif not available:next_task='request_skill_review'
    elif spread['unordered_mm']>25:next_task='reobserve_contact_regions'
    elif spread['ordered_mm']>25:next_task='verify_arm_assignment'
    else:next_task='screen_reach_and_sweep'
    return dict(asset=name,object_name=template['name'],guidance=template['method'],avoid=template['caution'].replace('；','，'),status=template['status'],skill=skill,has_profile=available,accepted=ob['accepted'],reference_local_m=ab.tolist(),span_m=float(np.linalg.norm(ab[0]-ab[1])),directions=len(rr),contact_regions_world_m=[v.tolist() for v in rr],transforms_world_object=[m.tolist() for m in mm],contact_span_uncertainty=spread,reasons=reasons,next_step=next_task,authorized=False)
def create(eb,out):
    out.mkdir(parents=True)
    rows=[]
    for f in sorted((eb/'fusion').glob('S??.json')):
        sid=f.stem
        roster=read(ROOT/'env/priors'/f.name)['inventory']
        keys={q['asset']:q['key'] for q in roster}
        results=[]
        for j,ob in enumerate(read(f)):
            r=propose(ob);a=r['asset'];k=keys.get(a,'unmatched')
            r.update(scene=sid,key=k,cluster=j)
            results.append(r)
            rows.append(dict(scene=sid,key=k,cluster=j,asset=a,name=r['object_name'],guidance=r['guidance'],avoid=r['avoid'],n_pose=r['directions'],span_mm=round(1e3*r['span_m'],2),has_profile=int(r['has_profile']),accepted=int(r['accepted']),**r['contact_span_uncertainty'],next_step=r['next_step'],authorized=0))
        (out/f.name).write_text(json.dumps(results,indent=2,ensure_ascii=False))
    write_csv(out/'contact_regions.csv',rows)
    report=dict(total=len(rows),profile=sum(q['has_profile'] for q in rows),candidate_count_gt1=sum(q['n_pose']>1 for q in rows),ordered_over25=sum(q['ordered_mm']>25 for q in rows),unordered_over25=sum(q['unordered_mm']>25 for q in rows),next_step={s:sum(q['next_step']==s for q in rows) for s in sorted(set(q['next_step'] for q in rows))},protocol='Max pairwise discrepancy of proposed regions under retained alternatives. The 25 mm criterion is a research screening threshold only. Swapping requires a new reach, wrist, obstruction and contact check. No closure or path authorized.')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':create(*map(Path,sys.argv[1:]))
