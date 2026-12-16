"""Move flagged task endpoints without changing scenes, objects, or class rules.

The extra low-obstacle map is only a conservative endpoint-selection screen.
Official navigation graphs and evaluation criteria remain byte-for-byte intact.
Physical validation is still required after materialization.
"""
import argparse, collections, copy, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon
import upgrade_connectivity as uc
from diversify_tasks_adjusted import corridor, overlap

uc.R=.03
R=.03
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def solve_scene(ep, evidence, objects, vertices, out, only=None, contact_screen=False, edge_maps=None, allow_control_region_change=False, center_clearance=.50, entrance_margin=.035):
    original=json.loads(ep.read_text());sid=original['id'];g=dict(np.load(ep.parent/'evaluation_grid.npz'))
    origin=g['origin'];shape=g['blocked'].shape
    flags=collections.defaultdict(set)
    for p in sorted((evidence/'checks'/sid).glob('*-T??-*.json')):
        d=json.loads(p.read_text())
        assert d['source_episode_sha256']==sha(ep),('Evidence belongs to different input',p)
        if not d['passed']:flags[d['task']].add('start' if d['mode']=='start_hold_turn' else 'goal')
    # S09-T05 has no safe long-route endpoint in its original component.
    # Exchange its band with T02 while preserving the scene-level 3/3/2 rule.
    if sid=='S09' and next(t for t in original['tasks'] if t['id']=='S09-T05')['length_band']=='long':flags['S09-T02'].add('goal')
    if only is not None:flags={t:v for t,v in flags.items() if t in only}
    low=np.load(evidence/'checks'/sid/'low-obstacle-diagnostic.npz')['blocked'].astype(bool)
    if contact_screen:
        contact_mask=np.zeros(shape,bool)
        for p in sorted((evidence/'checks'/sid).glob('*-T??-*.json')):
            record=json.loads(p.read_text())
            points=[c['position'] for c in record.get('contacts',[]) if not c.get('self')]
            # A stalled trial marks a candidate-exclusion zone, not an official obstacle.
            if not record['passed'] and record['reason']=='timeout':points += [s['position'] for s in record.get('samples',[])]
            for position in points:
                cell=np.rint((np.asarray(position[:2])-origin)[::-1]/R).astype(int)
                if all(0<=cell[i]<shape[i] for i in range(2)):contact_mask[tuple(cell)]=True
        low |= ndi.binary_dilation(contact_mask,iterations=2)
    if edge_maps is not None:
        extra=np.load(edge_maps/(sid+'.npz'));assert np.allclose(extra['origin'],origin) and float(extra['resolution'])==R
        low |= extra['blocked'].astype(bool)
    kernels={(o['asset_id'],o['yaw_deg']):uc.asset_kernels(objects/(o['asset_id']+'.npz'),o['yaw_deg']) for o in original['objects']}
    masks={}
    for state,field in [('initial','cell'),('parked','parking_cell')]:
        mask=g['blocked'].copy()
        for obj in original['objects']:mask|=uc.stamp(shape,kernels[obj['asset_id'],obj['yaw_deg']]['full'],obj[field])
        masks[state]=mask
    combined=masks['initial']|masks['parked']|low
    clear=ndi.distance_transform_edt(~combined)*R
    labels,_=ndi.label(g['initial_optimistic'],uc.STRUCT)
    safe=g['initial_nominal']&g['cleared_nominal']&(clear>=center_clearance)
    graphs={state:uc.graph(g[field]) for state,field in [('cleared','cleared_nominal'),('initial','initial_nominal'),('absent','nominal')]}
    subset_labels=[]
    for n in range(4):
        for subset in itertools.combinations(range(3),n):
            ll,_=ndi.label(uc.nav_with(g['optimistic'],original['objects'],kernels,'optimistic',subset),uc.STRUCT)
            subset_labels.append((list(subset),ll))
    gaps={int(k):ndi.distance_transform_edt(labels!=k)*R for k in np.unique(labels[safe]) if k}
    pointsets={};trees={};radius=float(np.linalg.norm(vertices,axis=1).max())
    for state in masks:
        for suffix,mask in [('',masks[state]),('_low',masks[state]|low)]:
            xy=origin+np.argwhere(mask)[:,::-1]*R
            pointsets[state+suffix]=xy;trees[state+suffix]=cKDTree(xy)
    def gap(point,yaw,state):
        ids=trees[state].query_ball_point(point,radius+.25)
        if not ids:return .25
        c,s=math.cos(yaw),math.sin(yaw)
        poly=Polygon(vertices@np.array([[c,s],[-s,c]])+point)
        return float(np.min(shapely.distance(poly,shapely.points(pointsets[state][ids])))-R/math.sqrt(2))
    entrance_cache={}
    def entrance(cell,heading,state):
        key=tuple(cell),round(heading,5),state
        if key in entrance_cache:return entrance_cache[key]
        goal=origin+np.asarray(cell)[::-1]*R
        for offset in [0]+[s*i*math.pi/8 for i in range(1,9) for s in (1,-1)]:
            yaw=heading+offset;direction=np.array([math.cos(yaw),math.sin(yaw)])
            points=[goal+t*direction for t in np.linspace(-.75,0,31)]
            if min(gap(p,yaw,state) for p in points)<.025:continue
            lowgap=min(gap(p,yaw,state+'_low') for p in points)
            # Mirror the physical checker's FIRST screened entrance selection.
            result={'passed':lowgap>=entrance_margin,'low_gap_m':lowgap,'heading_offset_rad':offset}
            entrance_cache[key]=result;return result
        result={'passed':False,'reason':'no_screened_straight_entrance'};entrance_cache[key]=result;return result
    endpoint_cache={}
    def options(task,end,move):
        old=np.asarray(task[end+'_cell']);key=tuple(old),move,bool(allow_control_region_change and task['class']=='no_interaction_optimal')
        if key in endpoint_cache:return endpoint_cache[key]
        if not move:return [tuple(old)]
        region=(labels>0) if allow_control_region_change and task['class']=='no_interaction_optimal' else (labels==labels[tuple(old)])
        pool=np.argwhere(safe&region);dist=np.linalg.norm(pool-old,axis=1)*R
        keep=dist>=.30;pool=pool[keep];dist=dist[keep]
        order=np.argsort(dist-.3*np.minimum(clear[tuple(pool.T)],.8))
        selected=[]
        for i in order:
            p=pool[i]
            if all(np.linalg.norm(p-n)*R>=.18 for n in selected):selected.append(p)
            if len(selected)>=110:break
        # Spatially distributed alternatives keep long routes feasible.
        remaining=pool[(pool[:,0]%9==0)&(pool[:,1]%9==0)]
        if len(remaining)>160:remaining=remaining[np.linspace(0,len(remaining)-1,160).astype(int)]
        for p in remaining:
            if all(np.linalg.norm(p-n)*R>=.25 for n in selected):selected.append(p)
        answer=[tuple(map(int,p)) for p in selected];endpoint_cache[key]=answer;return answer
    distances={}
    def tree(state,start):
        key=state,tuple(start)
        if key not in distances:
            graph,cells,index=graphs[state];node=int(index[start]);assert node>=0
            distances[key]=dijkstra(graph,indices=node,return_predecessors=True)
        return distances[key]
    bands=original['task_diversity']['length_band_thresholds_m']
    def band(length):return 'short' if length<=bands['short_max'] else 'medium' if length<=bands['medium_max'] else 'long'
    task_pools={}
    for task in original['tasks']:
        changed=flags.get(task['id'],set())
        if not changed:
            rr=np.rint((np.asarray(task['reference_route_xy_m'])-origin)[:,::-1]/R).astype(int)
            task_pools[task['id']]=[{'task':copy.deepcopy(task),'corridor':corridor(rr),'score':0,'changes':[]}];continue
        required=task['class']=='interaction_required';state='cleared' if required else 'initial';physical='parked' if required else 'initial'
        candidates=[]
        for widen in (False,True):
            starts=options(task,'start','start' in changed or widen);goals=options(task,'goal','goal' in changed or widen)
            choices=[];lengths=[]
            for start in starts:
                dd,pp=tree(state,start);absdd=tree('absent',start)[0] if not required else None
                for goal in goals:
                    node=int(graphs[state][2][goal]);length=float(dd[node]) if node>=0 else math.inf
                    if not np.isfinite(length) or length<5:continue
                    lengths.append(length)
                    if required and band(length)!=({'S09-T02':'long','S09-T05':'medium'}.get(task['id'],task['length_band'])):continue
                    if required and gaps[int(labels[start])][goal]<=.5:continue
                    if not required and abs(length-float(absdd[int(graphs['absent'][2][goal])]))>1e-7:continue
                    witnesses=[ss for ss,ll in subset_labels if ll[start] and ll[start]==ll[goal]]
                    if not witnesses or (required and not witnesses[0]) or (not required and witnesses[0]):continue
                    minimum=len(witnesses[0]);witnesses=[ss for ss in witnesses if len(ss)==minimum]
                    shift=sum(np.linalg.norm(np.asarray(p)-task[end+'_cell'])*R for end,p in [('start',start),('goal',goal)])
                    changed_extra=sum(tuple(p)!=tuple(task[end+'_cell']) for end,p in [('start',start),('goal',goal)] if end not in changed)
                    score=shift+2*changed_extra+.2*abs(length-task['cleared_route_length_m'])
                    choices.append((score,start,goal,length,witnesses))
            print('SEARCH',task['id'],'widen',widen,'starts',len(starts),'goals',len(goals),'eligible_pairs',len(choices),'length_range',(min(lengths),max(lengths)) if lengths else None,flush=True)
            choices.sort(key=lambda x:x[0])
            for score,start,goal,length,witnesses in choices:
                dd,pp=tree(state,start);graph,cells,index=graphs[state]
                rr=uc.route(cells,pp,int(index[start]),int(index[goal]));xy=origin+rr[:,::-1]*R
                heading=math.atan2(*(xy[-1]-xy[-2])[::-1]);oldroute=np.asarray(task['reference_route_xy_m']);oldheading=math.atan2(*(oldroute[-1]-oldroute[-2])[::-1])
                goal_changed=goal!=tuple(task['goal_cell'])
                entry={'passed':True,'unchanged_previously_passed_goal':True}
                if goal_changed or 'goal' in changed or abs(heading-oldheading)>.001:entry=entrance(goal,heading,physical)
                if not entry['passed']:continue
                t=copy.deepcopy(task);changes=[]
                for end,point in [('start',start),('goal',goal)]:
                    if tuple(task[end+'_cell'])!=point:
                        changes.append({'endpoint':end,'old_position_m':task[end+'_position_m'],'new_position_m':[*(origin+np.asarray(point)[::-1]*R).tolist(),0.],'shift_m':float(np.linalg.norm(np.asarray(point)-task[end+'_cell'])*R),'low_augmented_center_clearance_m':float(clear[point])})
                    t[end+'_cell']=list(point);t[end+'_position_m']=[*(origin+np.asarray(point)[::-1]*R).tolist(),0.]
                if start!=tuple(task['start_cell']):t['start_yaw_rad']=float(math.atan2(*(xy[1]-xy[0])[::-1]))
                t.update(reference_route_xy_m=xy.tolist(),cleared_route_length_m=length,length_band=band(length),initial_start_component=int(labels[start]),initial_goal_component=int(labels[goal]),minimum_relocations_in_optimistic_model=len(witnesses[0]))
                if required:t['optimistic_relocation_subset']=task['optimistic_relocation_subset'] if task['optimistic_relocation_subset'] in witnesses else witnesses[0]
                candidates.append({'task':t,'corridor':corridor(rr),'score':score,'changes':changes,'entrance':entry})
                if len(candidates)>=45:break
            if candidates:break
        if not candidates:raise RuntimeError(sid+' no safe geometry candidates for '+task['id'])
        task_pools[task['id']]=candidates
        print(sid,task['id'],'candidates',len(candidates),'best_shift_score',round(candidates[0]['score'],3),flush=True)
    order=sorted(task_pools,key=lambda k:len(task_pools[k]));selected={};used=collections.Counter()
    def choose(i):
        if i==len(order):
            witnesses={v for c in selected.values() for v in c['task'].get('optimistic_relocation_subset',[])}
            return len(witnesses)>=2
        tid=order[i]
        for c in task_pools[tid]:
            t=c['task'];ends=[tuple(t[e+'_cell']) for e in ('start','goal')]
            if any(used[p]>=2 for p in ends):continue
            if any(overlap(c['corridor'],x['corridor'])>.65 for x in selected.values()):continue
            selected[tid]=c;used.update(ends)
            if choose(i+1):return True
            used.subtract(ends);del selected[tid]
        return False
    assert choose(0),sid+' no jointly diverse endpoint assignment'
    d=copy.deepcopy(original);d['tasks']=[selected[t['id']]['task'] for t in original['tasks']]
    cg,cc,ci=graphs['cleared'];centers=[tuple(np.rint((np.asarray(z['center_xy_m'])-origin)[::-1]/R).astype(int)) for z in d['endpoint_regions']]
    zone_d=dijkstra(cg,indices=[int(ci[c]) for c in centers])
    for task in d['tasks']:
        for end in ('start','goal'):
            idx=int(ci[tuple(task[end+'_cell'])]);task[end+'_region']=d['endpoint_regions'][int(np.argmin(zone_d[:,idx]))]['id']
    corridors=[selected[t['id']]['corridor'] for t in d['tasks']];ovs=[overlap(x,y) for x,y in itertools.combinations(corridors,2)]
    report=copy.deepcopy(d['task_diversity']);ends=[tuple(t[e+'_cell']) for t in d['tasks'] for e in ('start','goal')]
    report.update(unique_endpoint_positions=len(set(ends)),maximum_endpoint_reuse=max(collections.Counter(ends).values()),route_corridor_iou_max_after=max(ovs),route_corridor_iou_mean_after=float(np.mean(ovs)),route_lengths_m=[t['cleared_route_length_m'] for t in d['tasks']],required_length_band_counts=dict(collections.Counter(t['length_band'] for t in d['tasks'] if t['class']=='interaction_required')),length_band_counts=dict(collections.Counter(t['length_band'] for t in d['tasks'])),endpoint_regions_used=len({t[e+'_region'] for t in d['tasks'] for e in ('start','goal')}),distinct_region_pairs=len({tuple(sorted([t['start_region'],t['goal_region']])) for t in d['tasks']}),layout_unchanged=True)
    assert report['required_length_band_counts']=={'short':3,'medium':3,'long':2}
    d['task_diversity']=report;d['endpoint_repair']={'source_episode_sha256':sha(ep),'screen_clearance_m':center_clearance,'entrance_margin_m':entrance_margin,'observed_contacts_screened':contact_screen,'object_layout_unchanged':True,'physical_validation_pending':True}
    write(out/sid/'episodes.json',d);np.savez_compressed(out/sid/'evaluation_grid.npz',**g)
    changes=[dict(task=t['id'],changes=selected[t['id']]['changes'],entrance=selected[t['id']].get('entrance'),old_reference_m=next(x for x in original['tasks'] if x['id']==t['id'])['cleared_route_length_m'],new_reference_m=t['cleared_route_length_m']) for t in d['tasks'] if selected[t['id']]['changes']]
    write(out/sid/'endpoint_changes.json',changes)
    print('SELECTED',sid,len(changes),'tasks',sum(len(t['changes']) for t in changes),'endpoints',flush=True)
    return {'scene':sid,'changes':changes,'diversity':report}

def main():
    ap=argparse.ArgumentParser()
    for name in ['source','evidence','objects','template','out']:ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--scene');ap.add_argument('--contact-screen',action='store_true');ap.add_argument('--edge-maps',type=Path);ap.add_argument('--allow-control-region-change',action='store_true')
    ap.add_argument('--center-clearance',type=float,default=.50);ap.add_argument('--entrance-margin',type=float,default=.035)
    a=ap.parse_args();assert a.center_clearance>=.50 and a.entrance_margin>=.035;assert a.out.resolve()!=a.source.resolve();assert not (a.out/'manifest.json').exists();a.out.mkdir(parents=True,exist_ok=True)
    vertices=np.asarray(json.loads((a.template/'g2_collision_footprint.json').read_text())['vertices'])
    reports=[]
    for ep in sorted(a.source.glob('S*/episodes.json')):
        if a.scene and ep.parent.name!=a.scene:continue
        reports.append(solve_scene(ep,a.evidence,a.objects,vertices,a.out,contact_screen=a.contact_screen,edge_maps=a.edge_maps,allow_control_region_change=a.allow_control_region_change,center_clearance=a.center_clearance,entrance_margin=a.entrance_margin))
    reports=[{'scene':p.parent.name,'changes':json.loads((p.parent/'endpoint_changes.json').read_text()),'diversity':json.loads(p.read_text())['task_diversity']} for p in sorted(a.out.glob('S*/episodes.json'))]
    write(a.out/'endpoint_repair_selection.json',{'source':str(a.source),'evidence':str(a.evidence),'scenes':reports,'physical_validation_pending':True})
if __name__=='__main__':main()
