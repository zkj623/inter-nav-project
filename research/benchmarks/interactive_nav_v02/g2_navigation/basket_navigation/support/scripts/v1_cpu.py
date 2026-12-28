"""Offline GRScenes V1 planning from sealed RGB-D estimates.

This script takes a sensor export, a public task and obstacle map, small
asset meshes, and a library of torque screens. It does not load the
evaluator, oracle poses, selected order, reference paths or outcome labels.
Its output is for human review only.
"""
import sys
sys.dont_write_bytecode=True
import argparse,json,math,csv,hashlib,os,itertools
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from scipy import ndimage as ndi
import planner
from planner import Instance,Scene,shortest_route
HERE=Path(__file__).resolve().parent
PITCH=.03
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8')as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda t:t.tolist())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(b,msg):
    if not b:raise ValueError(msg)
def allowed(tree):
    if isinstance(tree,dict):
        for k,v in tree.items():
            if k in ('authorized','physical_execution_authorized','auto_grasp_allowed'):checked(v is False,'execution flag')
            allowed(v)
    elif isinstance(tree,list):
        for v in tree:allowed(v)
    elif isinstance(tree,float):checked(math.isfinite(tree),'nonfinite input')
def pair_eval(obs,proposal):
    ctr=np.asarray(obs['sixd']['xyz_m']);anchors=np.asarray(obs['transfer']['reference_local_m'])
    checked(anchors.shape==(2,3)and ctr.shape==(3,),'invalid contact dimensions')
    checked(math.dist(ctr[:2],obs['xy'])<.08,'pose centers disagree')
    def place(h):
        u=math.radians(h);c,s=math.cos(u),math.sin(u)
        return anchors@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])+ctr
    def extent(headings):
        pts=[place(t)for t in headings]
        delta=lambda a,b:1000.*np.linalg.norm(a-b,axis=1).max()
        fixed=max(delta(t,pts[0])for t in pts)
        pair=max(min(delta(t,pts[0]),delta(t[::-1],pts[0]))for t in pts)
        return dict(ordered_spread_mm=fixed,pair_spread_mm=pair,hypotheses_deg=headings,anchors_world_m=pts,ordered_review=bool(fixed<=20.),pair_review=bool(pair<=20.))
    base=extent([obs['yaw'],*obs['alternatives']])
    next_=extent(proposal['hypotheses'])
    ready=obs['supported'] and bool(obs['sources']) and obs['seen']>=2 and len(proposal['used_views'])>=2
    for info in (base,next_):
        for label in ('ordered_review','pair_review'):info[label]=bool(info[label] and ready)
    return dict(input=base,reranked=next_,decision=proposal['decision'],frame='upright Z, yaw in degrees',authorized=False)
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
def occupancy(scene,background):
    locked=set();mask=np.zeros_like(scene.base['nominal'],dtype='uint8')
    if not background:return locked
    for x in background:
        uv=np.rint((np.asarray(x['hull_xy'])-scene.origin)/planner.R).astype('i4')
        cv2.fillConvexPoly(mask,uv,1)
    dist=ndi.distance_transform_edt(mask==0)*planner.R
    scene.base['nominal']&=dist>.51
    scene.base['blocked']|=dist<=.15
    for j,m in enumerate(scene.masks):
        if (m[1]['fit']&scene.base['blocked']).any() or dist[scene.cell(scene.items[j].park)]<=.51:locked.add(j)
    return locked
def check_route(s,points,mask,start,goal):
    if points is None or len(points)<2:return False
    way=np.array([s.cell(p) for p in points])
    if tuple(way[0])!=start or tuple(way[-1])!=goal:return False
    y,x=way.T
    return bool((np.abs(np.diff(way,axis=0))<=1).all() and mask[y,x].all() and mask[y[1:],x[:-1]].all() and mask[y[:-1],x[1:]].all())
def construct(folder,data,frames):
    obs=frames['measurements']
    planner.kernels.cache_clear()
    planner.R=PITCH
    with np.load(folder/'static.npz')as f:
        base={k:f[k]for k in ('origin','resolution','blocked','optimistic','nominal')}
        extras=f['collision']
    checked(abs(float(base['resolution'])-PITCH)<1.e-7,'pitch')
    checked(extras.shape==base['nominal'].shape and extras.dtype==bool,'projection')
    items=[];hidden=[]
    for row in data['inventory']:
        k=row['key'];o=obs[k];name=row['asset']
        checked(k==o['key'] and o['asset']==name and name.replace('_','').isalnum(),'roster mismatch')
        checked(len(o['xy'])==2 and len(row['park'])==2,'dimensions')
        checked(o['seen']==len(set(o['views'])) and math.isfinite(o['yaw']),'evidence')
        if not (o['supported']and o['sources']and o['seen']>=2 and o['fit_mm']<6.):hidden.append(len(items))
        items.append(Instance(k,name,tuple(o['xy']),o['yaw'],tuple(row['park'])))
    sc=Scene(base,items,folder.parents[1]/'object_assets')
    blocked=occupancy(sc,frames['clutter'])
    hidden=sorted(set(hidden)|blocked)
    wall=extras|sc.base['blocked']
    distance=ndi.distance_transform_edt(~wall)*PITCH
    return sc,hidden,wall,distance
def guard(sc,p,wall,d,by_key):
    s=sc.cell(p['start']);t=sc.cell(p['goal'])
    rec=dict(status='upstream_hold',route=None,distance_m=None,issues=[])
    if not p['route']:return rec
    ids=[by_key[q]for q in p['selected']]
    ok=sc.state(ids,'nominal')[0]&(d>.36)
    for a,i in zip(p['actions'],ids,strict=True):
        v=a['review']['approach_xyyaw']
        if not v or d[sc.cell(v)]<=.36:rec['issues'].append('approach_'+a['key'])
        if (sc.masks[i][1]['fit']&wall).any():rec['issues'].append('parking_'+a['key'])
    if check_route(sc,p['route'],ok,s,t):
        rec.update(status='kept',route=p['route'],distance_m=p['distance_m'])
    else:
        length,path=shortest_route(ok,s,t)
        if path is not None:
            way=sc.world(path).round(6).tolist();assert check_route(sc,way,ok,s,t)
            rec.update(status='rerouted',route=way,distance_m=length)
        else:rec['status']='inspect_static'
    return rec
def approach(sc,order,state,origin,j,wall,d):
    """Find a reachable base for inspection before manipulating this item.
    Screen sight lines and parking. Distinct stages still require transport,
    docking, joint feasibility, range validation and physical testing.
    """
    layer=state(order);a=sc.cell(origin)
    if not layer[a]:return None
    labels=ndi.label(layer,planner.FOUR)[0]
    o=sc.items[j];b=sc.cell(o.xy);radius=36
    lo=np.maximum(np.array(b)-radius,0)
    crop=labels[lo[0]:b[0]+radius+1,lo[1]:b[1]+radius+1]
    xy=np.argwhere(crop==labels[a])+lo
    if not len(xy):return None
    r=PITCH*np.linalg.norm(xy-b,axis=1)
    cost=np.abs(r-.72)+.03*PITCH*np.linalg.norm(xy-a,axis=1)-.5*np.minimum(.18,d[tuple(xy.T)]-.36)
    ordered=np.argsort(np.where((r>=.52)&(r<=1.02),cost,np.inf))
    target=np.asarray(o.xy)
    obstacles=wall.copy()
    for i in range(len(sc.items)):
        if i!=j:obstacles|=sc.masks[i][int(i in order)]['fit']
    for idx in ordered:
        if r[idx]<.52 or r[idx]>1.02:break
        z=xy[idx];line=np.rint(np.linspace(z,b,80)).astype(int)
        if obstacles[tuple(line.T)].any():continue
        length,steps=shortest_route(layer,a,tuple(z))
        if steps is None:continue
        path=sc.world(steps).round(6).tolist()
        assert len(path)==1 or check_route(sc,path,layer,a,tuple(z))
        pos=sc.world(z);delta=target-pos
        return dict(approach_xyyaw=[*pos,math.atan2(delta[1],delta[0])],length_m=length,path=path,clearance_m=d[tuple(z)],authorized=False)
    return None
def strategy(sc,p,v,wall,d,by_key,loads):
    ids=[by_key[k]for k in p['selected']]
    poses=[];failure=[];previous=[]
    def layer(q):return sc.state(q,'nominal')[0]&(d>.36)
    # Check each stage from the published start assuming an external skill
    # returns the robot there. No return leg or loaded motion is assumed proven.
    for j in ids:
        obj=sc.items[j];key=obj.key
        model=loads.get(obj.asset)
        stage=approach(sc,previous,layer,p['start'][:2],j,wall,d)
        park=sc.masks[j][1]['fit']
        clear=not (park&wall).any()and all(not (park&sc.masks[i][int(i in previous)]['fit']).any()for i in range(len(sc.items)) if i!=j)
        if not stage:failure.append('inspection_'+key)
        if not clear:failure.append('parking_'+key)
        poses.append(dict(key=key,asset=obj.asset,inspection_from_start=stage,park_review=bool(clear),template=model['status'] if model else 'missing',unloaded_torque_Nm=model['free_peak_Nm'] if model else None,authorized=False))
        previous.append(j)
    if not p['route']:decision='reobserve'
    elif not v['route']:decision='review_static_obstacle'
    elif not ids:decision='test_navigation_in_sim'
    elif failure:decision='replan_inspection_or_parking'
    elif any(z['template']=='reject_direct_quasistatic'for z in poses):decision='design_alternative_posture'
    else:decision='design_and_test_skill'
    return dict(decision=decision,stages=poses,issues=failure,scope='Each stage starts at the original start after hypothetical earlier placements. Paths lead to inspection points only.',physical_execution_authorized=False)

def process(folder,loads,dst,task=None):
    sid=folder.name
    data=read(folder/'request.json');pose=read(folder/'estimates.json')
    allowed(data);allowed(pose)
    checked(data['scene']==pose['scene']==sid and data['version']=='GRScenes-v1','scene mismatch')
    checked(set(pose)=={'scene','measurements','frames','clutter','angles','physical_execution_authorized'},'unrecognized fields')
    frames=pose['frames'];obs=pose['measurements']
    checked(len(data['inventory'])==len({k['asset']for k in data['inventory']})==3,'expected three distinct assets')
    expected={k['key']for k in data['inventory']}
    complete=set(obs)==set(pose['angles'])==expected
    evidence={};sealed=sha(folder/'estimates.json')
    if complete:
        sc,hidden,wall,d=construct(folder,data,pose)
        by_key={v.key:i for i,v in enumerate(sc.items)}
        for k,o in obs.items():
            a=pose['angles'][k]
            checked(a['asset']==o['asset'] and a['object_id']==k and a['baseline_deg']==o['yaw']and a['baseline_alternatives']==o['alternatives'],'angle binding')
            checked(np.allclose(a['xyz_m'],o['sixd']['xyz_m']),'rerank center')
            evidence[k]=dict(asset=o['asset'],xyz_m=o['sixd']['xyz_m'],yaw_deg=o['yaw'],rgb=o['sources'],fit_mm=o['fit_mm'],seen=o['seen'],pair=pair_eval(o,a),authorized=False)
    else:hidden=[]
    write(dst/'objects'/(sid+'.json'),dict(scene=sid,views=frames,evidence=evidence,complete=complete,source=sealed,physical_execution_authorized=False))
    rows=[]
    for t in data['tasks']:
        tid=t['id']
        if task and tid!=task:continue
        if complete:
            p=solve(sc,t,hidden)
            v=guard(sc,p,wall,d,by_key)
            p['protected_objects']=[sc.items[i].key for i in hidden]
            review=strategy(sc,p,v,wall,d,by_key,loads)
        else:
            p=dict(task=tid,start=t['start_position_m'],goal=t['goal_position_m'],selected=[],route=None,distance_m=None,actions=[],protected_objects=sorted(expected),physical_execution_authorized=False)
            v=dict(status='incomplete',route=None,distance_m=None,issues=['unobserved_geometry'])
            review=dict(decision='reobserve',stages=[],issues=['incomplete_inventory'],physical_execution_authorized=False)
        item=dict(task=tid,scene=sid,frame='world_m_Z_up',version='g2.v1.review.2',sensor_hash=sealed,nominal_after_parking=p,clearance_after_parking=v,interaction_review=review,physical_execution_authorized=False)
        allowed(item)
        assert not set(p['selected'])&set(p['protected_objects'])
        write(dst/'tasks'/(tid+'.json'),item)
        rows.append(dict(task=tid,views=frames,nominal=int(bool(p['route'])),guarded=int(bool(v['route'])),objects='|'.join(p['selected']),count=len(p['selected']),route_m=p['distance_m'],guarded_m=v['distance_m'],issues='|'.join(v['issues']),strong_issues='|'.join(review['issues']),decision=review['decision'],authorized=0))
    print('ROOM',sid,frames,len(rows),sum(r['nominal']for r in rows),sum(r['guarded']for r in rows),flush=True)
    return rows
def run():
    if not __debug__:raise SystemExit('Run without -O')
    ap=argparse.ArgumentParser(description='G2 review planner. CPU only. No actuation.')
    ap.add_argument('--data',type=Path,default=HERE/'inputs')
    ap.add_argument('--scene',choices=['S%02d'%i for i in range(1,11)])
    ap.add_argument('--task',help='One task identifier, for example S10-T02')
    ap.add_argument('--out',type=Path,required=True,help='New directory on the data volume')
    args=ap.parse_args();src=args.data.resolve();dst=args.out.resolve()
    scope=args.scene or (args.task[:3] if args.task else '')
    scenes=['S%02d'%i for i in range(1,11)]
    if scope:checked(scope in scenes,'unknown room');scenes=[scope]
    checked(not args.task or args.task in [s+'-T%02d'%i for s in scenes for i in range(1,11)],'unknown task')
    checked(not dst.exists() and dst.parent.is_dir(),'use a new output directory under an existing data directory')
    if os.name=='posix':checked(dst.parent.stat().st_dev!=Path('/').stat().st_dev,'choose the data disk')
    if os.name=='nt':checked(dst.drive.lower()!=os.environ.get('SystemDrive','C:').lower(),'choose the data disk')
    if src==HERE/'inputs':
        for k,h in read(HERE/'inputs.sha256.json').items():checked(sha(src/k)==h,'input mismatch '+k)
    loads=read(src/'templates.json')
    allowed(loads)
    dst.mkdir()
    rows=[]
    for sid in scenes:rows+=process(src/'rooms'/sid,loads,dst,args.task)
    assert len(rows)==(1 if args.task else 10*len(scenes))
    with (dst/'queue.csv').open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    reviews=[read(p)for p in sorted((dst/'objects').glob('*.json'))]
    subjects=[c['pair'] for r in reviews for c in r['evidence'].values()]
    stats=dict(view_count=sum(r['views'] for r in reviews),rooms=len(scenes),tasks=len(rows),nominal=sum(r['nominal']for r in rows),guarded=sum(r['guarded']for r in rows),guarded_with_flags=sum(r['guarded']and bool(r['issues'])for r in rows),actions=sum(r['count']for r in rows),pair_before=sum(q['input']['pair_review'] for q in subjects),pair_after=sum(q['reranked']['pair_review']for q in subjects),queue=Counter(r['decision']for r in rows),files={str(f.relative_to(dst).as_posix()):sha(f)for f in dst.rglob('*') if f.is_file()},physical_execution_authorized=False)
    write(dst/'summary.json',stats)
    print('REVIEW',stats['tasks'],stats['nominal'],stats['guarded'],stats['pair_before'],stats['pair_after'],dict(stats['queue']),flush=True)
if __name__=='__main__':run()
