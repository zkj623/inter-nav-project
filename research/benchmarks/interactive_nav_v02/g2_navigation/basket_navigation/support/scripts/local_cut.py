"""Conditionally necessary obstacles for a robot with a partial observation.

A single visible object's footprint can disconnect the static map by itself.
If so, ignoring other objects cannot make a path possible while it is fixed.
This is a necessary condition in the selected grid model only. Return the
object for another observation, never issue a route or a motion command.
"""
import os,sys,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from functools import lru_cache
from planner import Scene,kernels,stamp,FOUR,shortest_route
ROOT=Path(os.environ['ROOT']);R=ROOT/'results'
LIB=Path(os.environ['G2_MODEL_ROOT'])/'object_assets'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    staging=f.with_suffix('.partial')
    staging.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda z:z.tolist()))
    staging.replace(f)
def link(grid,s,g):
    if not(grid[s] and grid[g]):return False
    c=ndi.label(grid,FOUR)[0]
    return bool(c[s]==c[g])
@lru_cache(2)
def maps(sid):
    d=ROOT/'env/priors';prior=read(d/(sid+'.json'))
    with np.load(d/(sid+'.npz')) as z:base=Scene({k:z[k] for k in ['nominal','optimistic','blocked','origin','resolution']},[],LIB)
    return base,prior
def decide(tid,obs,fg,src):
    sid=tid[:3];base,prior=maps(sid)
    m=base.base['nominal'];items={i['asset']:i['key'] for i in prior['inventory']}
    job=next(v for v in prior['tasks'] if v['id']==tid)
    s=base.cell(job['start_position_m']);t=base.cell(job['goal_position_m'])
    assert link(m,s,t)
    _,static=shortest_route(m,s,t)
    candidates=[]
    for j,(v,extra) in enumerate(zip(obs,fg,strict=True)):
        z=v['multi'];name=z['asset'];key=items.get(name)
        reasons=[r for r in v['rescan_reasons'] if r!='no_rgb_corroboration']
        sound=not reasons
        rgb=v['rgb']['corroboration'][:]
        if extra.get('match'):rgb.append('masked_clip')
        if not rgb:reasons.append('no_rgb_corroboration')
        if key is None:reasons.append('outside_roster')
        c=base.cell(z['xy']);angles=[z['yaw'],*z['other_yaws_deg']]
        def mask(a):return stamp(m.shape,kernels(str(LIB/(name+'.npz')),round(a%360.,3))['nominal'],c)
        a=mask(angles[0])
        core=np.ones_like(m)
        if sound and key:
            for y in angles:
                for v2 in (y,y+3.,y-3.):core &= mask(v2)
            # Robust to a 25mm shift along grid axes and any listed orientation.
            core=ndi.binary_erosion(core,structure=FOUR)
        else:core[:]=False
        primary=not link(m&~a,s,t);monotone=not link(m&~core,s,t)
        row=dict(cluster=j,key=key,asset=name,xy=z['xy'],yaw=z['yaw'],yaw_hypotheses=angles,fit_mm=z['fit_m']*1e3,semantic_sources=rgb,views=len(v['views']),eligible_pose=sound and key is not None,dist_m=math.dist(z['xy'],job['start_position_m'][:2]),on_reference_path=bool(a[tuple(static.T)].any()),single_obstacle_cut=primary,core_cut=monotone,hold=reasons,modality=v['rgb'],orientation=v['pose6d']['primary']['quat_xyzw'],evidence=v['views'])
        candidates.append(row)
    known={};proof=[]
    for x in candidates:
        if x['eligible_pose']:known.setdefault(x['key'],[]).append(x)
    for x in candidates:
        if x['key'] in known and len(known[x['key']])>1:x['hold'].append('duplicate_asset')
        if not x['hold'] and x['core_cut']:
            assert x['single_obstacle_cut']
            proof.append(x['key'])
    proof.sort()
    return dict(version='local-cut-1',task=tid,frames=src,measurements=candidates,geometric_roster=sorted(k for k,v in known.items() if len(v)==1),missing=sorted(k for k in items.values() if len(known.get(k,[]))!=1),necessary_candidates=proof,request='confirm_approach_and_new_view' if proof else 'gather_more_evidence',physical_execution_authorized=False,route=None,scope='Measured candidate whose conservative common footprint alone closes a path in the static nominal grid. The core intersects all suggested headings with discrete +/-3deg probes, eroded by one 4-neighbour grid cell. Other objects are ignored only for a necessary-obstacle test. Does not certify motion, accessibility, sufficient clearance, or definitive identity.')
def run(eb,dest):
    dest.mkdir()
    for i in range(1,11):
        sid='S%02d'%i
        a=eb/'fusion'/(sid+'.json');b=eb/'foreground'/(sid+'.json')
        for q in maps(sid)[1]['tasks']:
            tid=q['id']
            p=decide(tid,read(a),read(b)['pred'],dict(source=eb.name,sha256=[sha(a),sha(b)]))
            save(dest/(tid+'.json'),p)
        print(sid,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
