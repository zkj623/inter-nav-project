"""V1: run the topology and object-choice planner with supplied poses.
No ground-truth route or relocation subset is used by solve(). Labels in grade()
are read after sealing the candidate routes. This is an oracle-pose upper bound.
"""
from pathlib import Path
from v1_release import V,ROOT,R,OLD,MODEL,BENCH,read,sha,emit,table
import sys,math,csv,itertools,os
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
import planner
from planner import Scene,Instance,shortest_route
PITCH=.03
def select_pitch(raw):
    assert abs(float(raw['resolution'])-PITCH)<1.e-7,'this entry point requires the V1 grid'
    planner.kernels.cache_clear()
    planner.R=PITCH
def model(public,sid,observations):
    with np.load(public/'inputs'/(sid+'.npz')) as z:
        assert set(z.files)=={'nominal','optimistic','origin','resolution','blocked','base_blocked','floor'}
        static={k:z[k] for k in z}
    select_pitch(static)
    data=read(public/'inputs'/(sid+'.json'))
    assert all(set(v)=={'id','start_position_m','goal_position_m','start_yaw_rad','goal_tolerance_m'} for v in data['tasks'])
    items=[]
    assert len(observations)==len(data['inventory'])==3
    for q in data['inventory']:
        k=q['key'];m=observations[k]
        assert m['asset']==q['asset'] and len(m['xy'])==2
        items.append(Instance(k,q['asset'],tuple(m['xy']),float(m['yaw']),tuple(q['park'])))
    return data,Scene(static,items,MODEL/'object_assets')
def solve(scene,t,hidden=()):
    s=scene.cell(t['start_position_m']);g=scene.cell(t['goal_position_m'])
    original=scene.options[:]
    scene.options=[c for c in original if not set(c)&set(hidden)]
    outcome=scene.search(s,g)
    scene.options=original
    keys=[q.key for q in scene.items]
    mandatory=[]
    for j in range(len(keys)):
        mask=scene.base['nominal'] & ~scene.masks[j][0]['nominal']
        u=ndi.label(mask,planner.FOUR)[0]
        if not u[s] or u[s]!=u[g]:mandatory.append(keys[j])
    proposal=dict(task=t['id'],frame='world, m, Z up',start=t['start_position_m'],goal=t['goal_position_m'],mandatory=mandatory,selected=[],actions=[],route=None,distance_m=None,physical_execution_authorized=False)
    if outcome is None:return proposal
    ids=outcome['ids']
    assert not set(ids)&set(hidden)
    mask,_=scene.state(ids,'nominal')
    distance,route=shortest_route(mask,s,g)
    assert distance is not None
    steps=[]
    for i,probe in zip(ids,outcome['approaches'],strict=True):
        o=scene.items[i]
        steps.append(dict(key=o.key,asset=o.asset,xy=o.xy,yaw=o.yaw,park=o.park,screen=planner.screen_skill(o.asset),review=probe))
    selected=[keys[j] for j in ids]
    assert set(mandatory)<=set(selected)
    proposal.update(selected=selected,actions=steps,route=scene.world(route).round(6).tolist(),distance_m=distance,approach_flags=outcome['flags'],assumption='Nominal footprint. Path assumes all listed objects already at assigned parks. No transport, arm IK, sensing or actuation validated.')
    return proposal
def reference(public,dest):
    assert dest.parent==public.parent==R and __debug__
    integrity=read(public/'integrity.json')
    assert not integrity['different'] and sha(V/'manifest.json')==integrity['sha256']['manifest.json']
    assert read(public/'summary.json')['inputs']==sha(public/'input_hashes.csv')
    dest.mkdir()
    sealed={};parts={}
    with (public/'input_hashes.csv').open() as f:hashes={x['scene']:x for x in csv.DictReader(f)}
    for sid in sorted(hashes):
        for dot,k in [('.json','tasks'),('.npz','grid')]:
            assert hashes[sid][k]==sha(public/'inputs'/(sid+dot))
        objects=read(V/sid/'episodes.json')['objects']
        poses={m['instance_id']:dict(asset=m['asset_id'],xy=m['position_m'][:2],yaw=m['yaw_deg']) for m in objects}
        data,scene=model(public,sid,poses)
        parts[sid]=dict(objects=poses,source=sha(V/sid/'episodes.json'))
        for t in data['tasks']:
            p=solve(scene,t)
            p.update(source='known_pose_simulation_oracle',layout=hashes[sid]['grid'],pitch_m=.03)
            f=dest/'proposals'/(t['id']+'.json');emit(f,p)
            sealed[t['id']]=sha(f)
        print('CANDIDATES',sid,len(sealed),flush=True)
    assert len(sealed)==100
    emit(dest/'complete.json',dict(source=sha(public/'summary.json'),layout=parts,tasks=sealed,code=sha(Path(__file__)),planner=sha(Path(planner.__file__)),physical_execution_authorized=False))
def evaluator(sid):
    from v1_gridcheck import reconstructed,masks
    e=reconstructed(sid)
    with (R/'v1grid01/grids.csv').open() as f:
        row=next(z for z in csv.DictReader(f) if z['scene']==sid)
    assert row['grid']==sha(V/sid/'evaluation_grid.npz') and row['episodes']==sha(V/sid/'episodes.json')
    delta=masks(e)
    assert all(int(row[k])==v for k,v in delta.items())
    assert delta==dict(initial_nominal=0,initial_optimistic=0,stored_free_only=0,rebuilt_free_only=236 if sid=='S07' else 0)
    e.extra=e.maps['nominal',e.opts[-1]]&~e.grid['cleared_nominal']
    return e
def grade(dest):
    sealed=read(dest/'complete.json')
    assert len(sealed['tasks'])==100 and not sealed['physical_execution_authorized']
    prior_seal=read(R/'known_v1a/complete.json')
    assert prior_seal['tasks']==sealed['tasks']
    rows=[];steps=[];changes=[];failures=[]
    for sid in sorted(sealed['layout']):
        e=evaluator(sid)
        import upgrade_connectivity as uc
        assert sha(V/sid/'episodes.json')==sealed['layout'][sid]['source']
        for task in e.meta['tasks']:
            tid=task['id'];source=dest/'proposals'/(tid+'.json')
            assert sha(source)==sealed['tasks'][tid]
            v=read(source);keys=v['selected']
            ids=[e.by_key[k] for k in keys] if v['route'] else None
            result=e.score(task,ids,v['route'])
            s=tuple(task['start_cell']);g=tuple(task['goal_cell'])
            assert tid==v['task'] and not v['physical_execution_authorized']
            must=[]
            for k,j in e.by_key.items():
                free=e.grid['nominal']&~uc.stamp(e.grid['nominal'].shape,e.proj[e.obj[j]['asset_id'],e.obj[j]['yaw_deg']]['nominal'],e.obj[j]['cell'])
                if not e.flood(free,s,g):must.append(k)
            assert sorted(must)==sorted(v['mandatory'])
            # Test whether ANY point in the 0.50 m disk is reachable before moving anything.
            initial=e.maps['nominal',()]
            cc=ndi.label(initial,planner.FOUR)[0];y,x=np.ogrid[:cc.shape[0],:cc.shape[1]]
            circle=(y-g[0])**2+(x-g[1])**2<=(task['goal_tolerance_m']/.03)**2
            accessible=bool(cc[s] and (cc[circle]==cc[s]).any())
            valid=bool(result['gate_ok'] and result['minimal'] and result['path_ok'])
            if not valid:failures.append(tid)
            extra_grid=e.maps['nominal',tuple(sorted(ids or []))]&~e.extra
            result.update(robust_path=int(e.check_path(v['route'],extra_grid,s,g)),robust_connected=int(e.flood(extra_grid,s,g,4)))
            rows.append(dict(scene=sid,**result,verified=int(valid),goal_region_initial=int(accessible),necessary=len(must),keys='|'.join(keys),single_cuts='|'.join(must),path_m=v['distance_m'],approach_flags=v.get('approach_flags')))
            for j,z in enumerate(v['actions']):
                steps.append(dict(task=tid,ordinal=j+1,key=z['key'],asset=z['asset'],mode=z['screen'],straight_m=math.dist(z['xy'],z['park']),approach=int(z['review']['approach_xyyaw'] is not None),parking=int(z['review']['parking_clear'])))
            old=read(R/'selected78/delivery/handoff'/(tid+'.json'))
            prior=old['selected'];oldroute=old['route']
            stale=[e.by_key[k] for k in prior] if oldroute else None
            eligible=e.score(task,stale,None)
            goal_ok=int(oldroute is not None and math.dist(oldroute[-1][:2],task['goal_position_m'][:2])<=task['goal_tolerance_m'])
            changes.append(dict(task=tid,had_route=int(bool(oldroute)),previous='|'.join(prior),current='|'.join(keys),same_set=int(bool(oldroute) and set(prior)==set(keys)),old_set_minimal=eligible['minimal'],old_set_connects=eligible['connected'],previous_goal_still_in_radius=goal_ok))
        print('GRADED',sid,len(rows),flush=True)
    table(dest/'tasks.csv',rows);table(dest/'actions.csv',steps);table(dest/'migration.csv',changes)
    summary=dict(robust_path=sum(v['robust_path'] for v in rows),robust_connected=sum(v['robust_connected'] for v in rows),equivalent_to_first_proposals=True,grid_discrepancy=sha(R/'v1grid01/summary.json'),verified=sum(z['verified'] for z in rows),checks='verified = exact nominal path, matched task gate and nominal minimum count',n=len(rows),required=sum(z['required'] for z in rows),initial_goal_disk=sum(z['goal_region_initial'] for z in rows),interaction_with_direct_disk=sum(z['required']*z['goal_region_initial'] for z in rows),moved=Counter(t['actions'] for t in rows),cuts=sum(z['necessary'] for z in rows),steps=len(steps),modes=Counter(z['mode'] for z in steps),approach_flags=sum(z['approach_flags'] or 0 for z in rows),failed=failures,migration={k:sum(z[k] for z in changes) for k in ['had_route','same_set','old_set_minimal','old_set_connects','previous_goal_still_in_radius']},protocol=sha(dest/'complete.json'),physical_execution_authorized=False,scope='Known-pose V1 diagnostic only. Main scoring uses subset maps rebuilt from explicit object placements. Robust path/connected additionally block all 236 extra cells in S07 cleared_nominal for EVERY subset, as a sensitivity check. The original release is never changed. Static public input plus exact model placements. No use of reference path for planning. Original scene rasterizer and an independent flood-fill/edge check for grading. Mobility of the selected objects is assumed. Old set uses V0 78-frame handoffs; it tests reusing object IDs with new V1 parking positions, not old motion or pure geometry alone.')
    emit(dest/'summary.json',summary)
    print('V1 PLAN',len(rows),summary['verified'],summary['steps'],summary['migration']['old_set_minimal'],flush=True)
if __name__=='__main__':
    public,dest=[Path(x).resolve() for x in sys.argv[1:3]]
    if len(sys.argv)==3:reference(public,dest)
    grade(dest)
