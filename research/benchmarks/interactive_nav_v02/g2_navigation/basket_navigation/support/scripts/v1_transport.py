"""V1 staged geometry review using G2 demonstration envelopes.

Each published start and release state stays fixed. A plan can only become
more restrictive. Local approach, four-height transfer, retreat and final
navigation are considered in sequence. No claim of an IK or execution pass.
"""
from pathlib import Path
import sys,os,math,copy,itertools
from collections import Counter
from functools import lru_cache
import numpy as np,cv2
from scipy import ndimage as ndi
import planner,staging
from staging import view,obstacle,library,dilated,overlap
from perception import rotation
from v1_release import R,ROOT,sha,emit,read,table
from v1_guard import view as problem,load_geo,check_route

def pt(p):return [int(q) for q in p]
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def key(ids):return tuple(sorted(ids))
def connector(scene,ok,a,b):
    tag=ndi.label(ok,planner.FOUR)[0]
    if not tag[a] or tag[a]!=tag[b]:return None
    if a==b:return dict(length_m=0.,path=[scene.world(a).round(6).tolist()])
    d,p=planner.shortest_route(ok,a,b);assert p is not None
    route=scene.world(p).round(6).tolist()
    assert check_route(scene,route,ok,a,b)
    return dict(length_m=float(d),path=route)
def corridor(scene,mask,start,heading):
    # Use exact cells on the sampled standoff line. No diagonal corner cutting.
    p=scene.cell(start);pre=[p];yield p,pre[:]
    for step in np.arange(.008,.501,.008):
        try:q=scene.cell(np.asarray(start)-step*heading)
        except ValueError:break
        if p==q:continue
        if not (mask[q] and mask[p[0],q[1]] and mask[q[0],p[1]]):break
        pre.append(q);yield q,pre[:]
        p=q

class Transfer:
    def __init__(self,sid,scene,objects):
        self.sid=sid;self.scene=scene;self.observations=objects
        assert abs(planner.R-.03)<1e-6
        staging.R=planner.R;staging.view.cache_clear();staging.obstacle.cache_clear()
        folder=R/'v1bands01'/sid
        rec=read(folder/'summary.json');geo=load_geo(sid,R/'v1geo01')
        assert rec['profile']==sha(R/'sweeps01/library.json') and rec['array']==sha(folder/'four.npz')
        with np.load(folder/'four.npz') as z:
            self.layers=z['obstacle_bands']
            assert np.allclose(z['origin'],scene.origin) and np.array_equal(self.layers.any(0),geo['full'])
            assert np.allclose(z['band_limits'],library()['limits']) and np.array_equal(z['low'],geo['low'])
        self.fix=scene.base['blocked']|geo['full']|geo['low']
        self.close=ndi.distance_transform_edt(~self.fix)*.03<=.36
        self.layers|=(scene.base['blocked']&~geo['full'])[None,:,:]
        self.layers[0]|=geo['low']
        self.others=[];self.anchor={};self.memo={};self.hold={}
        for o in scene.items:
            cell=scene.cell
            z=obstacle(o.asset,round(o.yaw,3))
            self.others.append([np.stack([planner.stamp(self.fix.shape,b,cell(t)) for b in z]) for t in (o.xy,o.park)])

    def context(self,prev,j):
        tag=(key(prev),j)
        if tag in self.memo:return self.memo[tag]
        occ=self.layers.copy();free=self.scene.base['nominal']&~self.close
        for k,it in enumerate(self.scene.items):
            if k==j:continue
            i=int(k in prev)
            occ|=self.others[k][i]
            free&=~self.scene.masks[k][i]['nominal']
        self.memo[tag]=occ,free
        return occ,free

    def layer(self,prev):
        tag=key(prev)
        if tag not in self.anchor:
            ok=self.scene.state(tag,'nominal')[0]&~self.close
            self.anchor[tag]=(ok,ndi.label(ok,planner.FOUR)[0])
        return self.anchor[tag]

    def dock(self,prev,j,angle,place,origin):
        s=self.scene;o=s.items[j];before=bool(place)
        arr=key((*prev,j)) if place else key(prev)
        mask,labels=self.layer(arr)
        xy=o.park if place else o.xy
        R2=rotation(angle)[:2,:2]
        center=np.asarray(xy)-R2@library()['assets'][o.asset]['xy']
        info=dict(base_xy=center.tolist(),yaw_deg=angle,staging=None,line=None,base_ok=False,stowed_ok=False,transition_ok=False,connected=False)
        try:base=s.cell(center)
        except ValueError:return info
        occ,free=self.context(prev,j);item=self.others[j][int(place)]
        stow=view(o.asset,angle,'standby')
        phase=view(o.asset,angle,'swept')
        folded=occ|item
        hits=overlap(folded,stow,base);sweep=overlap(occ,phase,base)
        info.update(cell=pt(base),base_ok=bool(free[base]),stowed_ok=not any(hits),transition_ok=not any(sweep),standby_hits=hits,swept_hits=sweep)
        if not info['base_ok'] or any(hits):return info
        tag=labels[origin]
        if not tag:return info
        # Test the final half metre of holonomic docking explicitly against
        # the folded robot. The target can stand close to the folded hands.
        for q,line in corridor(s,free,center,R2[:,0]):
            if any(overlap(folded,stow,q)):break
            if len(line)>1:
                u=line[-2]
                if any(overlap(folded,stow,(u[0],q[1]))) or any(overlap(folded,stow,(q[0],u[1]))):break
            if mask[q] and labels[q]==tag:
                info.update(connected=True,staging=pt(q),line=[pt(a) for a in line])
                break
        return info

    def study(self,prev,j,hyp,a,start):
        s=self.scene;o=s.items[j];profile=library()['assets'][o.asset]
        angle=round((a-profile['yaw'])%360.,3)
        old=key(prev)
        pa=self.dock(old,j,angle,False,start);pb=self.dock(old,j,angle,True,start)
        occ,free=self.context(old,j)
        park_hit=(s.masks[j][1]['fit']&self.fix).any() or any((s.masks[j][1]['fit']&s.masks[k][int(k in prev)]['fit']).any() for k in range(len(s.items)) if k!=j)
        flags=[]
        if park_hit:flags.append('parking')
        for code,pt0 in [('pick',pa),('place',pb)]:
            for k in ('base_ok','stowed_ok','transition_ok','connected'):
                if not pt0[k]:flags.append(code+'_'+k)
        q=dict(key=o.key,asset=o.asset,hypothesis=hyp,object_yaw_deg=a,base_yaw_deg=angle,pick=pa,place=pb,parking_clear=not bool(park_hit),transfer=False,margin_cell=False,loaded=None,reasons=flags,authorized=False)
        if not flags:
            t=(old,j,angle)
            p,g=tuple(pa['cell']),tuple(pb['cell'])
            if t not in self.hold:
                swept=view(o.asset,angle,'hold')
                ok=free&~dilated(occ,swept)
                safer=ndi.binary_erosion(ok,structure=planner.FOUR)
                route=connector(s,safer,p,g)
                self.hold[t]=(route is not None,route or connector(s,ok,p,g))
            margin,path=self.hold[t]
            if not path:flags.append('loaded_path')
            else:q.update(transfer=True,margin_cell=margin,loaded=path)
        return q

    def directions(self,j):
        # Forward demonstration. A reverse or ambiguous orientation is only
        # a request for reinspection, never an execution permission.
        ob=self.scene.items[j];u=[('primary',ob.yaw)]
        for a in self.observations.get(ob.key,{}).get('alternatives',[]):
            u.append(('observed_ambiguity',float(a)))
        u.append(('reverse_hypothesis',(ob.yaw+180.)%360))
        pairs=[]
        for name,y in u:
            if all(abs((a-y+180)%360-180)>=5 for _,a in pairs):pairs.append((name,y))
            if len(pairs)==7:break
        return pairs

    def candidates(self,prev,j,start):
        ob=self.scene.items[j]
        if ob.asset not in library()['assets']:return []
        return [self.study(prev,j,name,a,start) for name,a in self.directions(j)]

    def plan(self,t,p,c):
        s=self.scene;start=s.cell(p['start']);target=s.cell(p['goal'])
        lookup={z.key:i for i,z in enumerate(s.items)}
        new=dict(id=t['id'],start=p['start'],goal=p['goal'],selected=p['selected'],guard_status=c['status'],guard_risks=c['approach_risks'],ordered=[],review='reobserve',tests=[],path=[],physical_execution_authorized=False)
        assert p['selected']==c['selected'] and not p['physical_execution_authorized'] and not c['physical_execution_authorized']
        if not c['route']:
            new['review']='route_hold'
            return new
        if not p['selected']:
            assert check_route(s,c['route'],self.layer(())[0],start,target)
            new.update(review='direct_review',path=[dict(mode='navigation',length_m=c['distance_m'],path=c['route'])])
            return new
        ids=tuple(lookup[q] for q in p['selected'])
        assert check_route(s,c['route'],self.layer(ids)[0],start,target)
        all_cases={}
        ranking=[]
        for order in itertools.permutations(ids):
            prev=[];slots=[]
            for j in order:
                mark=(key(prev),j)
                if mark not in all_cases:
                    q=self.candidates(prev,j,start)
                    ref=len(new['tests'])
                    new['tests'].append(dict(key=s.items[j].key,asset=s.items[j].asset,previous=[s.items[z].key for z in mark[0]],cases=q))
                    all_cases[mark]=ref
                ref=all_cases[mark];q=new['tests'][ref]['cases']
                best=next((k for k,b in enumerate(q) if b['transfer']),None)
                slots.append(dict(key=s.items[j].key,test=ref,pick=best,review='skill_missing' if not q else 'no_transfer' if best is None else 'confirm_heading' if best else 'review_demo'))
                prev.append(j)
            missing=sum(z['pick'] is None for z in slots)
            alt=sum(z['pick'] not in (0,None) for z in slots)
            ranking.append(((missing,alt,order!=ids),order,slots))
        rank,order,new['ordered']=min(ranking,key=lambda z:z[0])
        new['reordered']=bool(rank[2])
        if rank[0]:
            new['review']='skill_missing' if any(q['review']=='skill_missing' for q in new['ordered']) else 'geometry_hold'
            return new
        new['review']='confirm_heading' if rank[1] else 'review_demo'
        # Construct a connected sequence rather than restarting from the
        # start for each item. Dock links are sampled separately.
        prev=[];origin=start
        for j,z in zip(order,new['ordered'],strict=True):
            q=new['tests'][z['test']]['cases'][z['pick']]
            assert q['transfer']
            entry=connector(s,self.layer(prev)[0],origin,tuple(q['pick']['staging']))
            assert entry is not None
            new['path'].append(dict(mode='approach',key=q['key'],**entry))
            for mode,m in [('dock','pick'),('retreat','place')]:
                pts=q[m]['line'][::-1] if m=='pick' else q[m]['line']
                line=s.world(pts)
                if m=='place':
                    new['path'].append(dict(mode='loaded',key=q['key'],**q['loaded']))
                new['path'].append(dict(mode=mode,key=q['key'],path=line.round(6).tolist(),length_m=float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum())))
            origin=tuple(q['place']['staging']);prev.append(j)
        finish=connector(s,self.layer(prev)[0],origin,target)
        assert finish is not None
        new['path'].append(dict(mode='finish',**finish))
        new['total_m']=sum(q['length_m'] for q in new['path'])
        return new

def run(parent,sid,source,guarddir,stream):
    assert __debug__ and parent.parent==source.parent==guarddir.parent==R
    folder=parent/sid;assert not folder.exists()
    tag=stream if stream else sid
    meta=read(guarddir/'complete.json');file=guarddir/(tag+'.json')
    assert meta['source']==source.name and meta['checksums'][tag]==sha(file)
    screen=read(file)
    data,b,plans,digest=problem(sid,source,stream)
    assert digest==screen['source'] and screen['scene']==sid
    assert screen['static']==sha(R/'v1geo01'/sid/'static.npz')
    if stream:
        measures=read(source/'fusion'/(tag+'.json'))['measurements']
    else:measures={}
    engine=Transfer(sid,b,measures) if b is not None else None
    rows=[];steps=[];hashes={}
    folder.mkdir(parents=True)
    for task in data['tasks']:
        tid=task['id'];p=plans[tid];c=screen['tasks'][tid]
        if engine is None:
            assert not c['route']
            proposal=dict(id=tid,review='perception_hold',selected=[],ordered=[],tests=[],path=[],physical_execution_authorized=False)
        else:proposal=engine.plan(task,p,c)
        g=folder/(tid+'.json');emit(g,proposal);hashes[tid]=sha(g)
        rows.append(dict(task=tid,scene=sid,source=tag,guard=int(bool(c['route'])),guard_risks='|'.join(c['approach_risks']),selected='|'.join(c['selected']),ordered='|'.join(r['key'] for r in proposal['ordered']),review=proposal['review'],reordered=int(proposal.get('reordered',False)),path_m=proposal.get('total_m'),segments=len(proposal['path'])))
        for step in proposal['ordered']:
            group=proposal['tests'][step['test']]
            variants=group['cases']
            good=[z for z in variants if z['transfer']]
            steps.append(dict(task=tid,key=step['key'],asset=group['asset'],previous='|'.join(group['previous']),profile=int(bool(variants)),angles=len(variants),passing=len(good),primary=int(bool(variants and variants[0]['transfer'])),pick=int(any(z['pick']['connected'] and z['pick']['transition_ok'] for z in variants)),place=int(any(z['place']['connected'] and z['place']['transition_ok'] and z['parking_clear'] for z in variants)),clear_cell=int(any(z['margin_cell'] for z in good)),review=step['review'],first_reasons='|'.join(variants[0]['reasons']) if variants else 'missing_profile'))
    table(folder/'tasks.csv',rows)
    if steps:table(folder/'steps.csv',steps)
    report=dict(scene=sid,source=source.name,stream=tag,source_sha=digest,guard=sha(file),profile=sha(R/'sweeps01/library.json'),static=sha(R/'v1bands01'/sid/'four.npz'),code=sha(Path(__file__)),tasks=hashes,review=Counter(r['review'] for r in rows),steps=len(steps),counts={k:sum(int(bool(v[k])) for v in steps) for k in ['profile','primary','pick','place','passing','clear_cell']},physical_execution_authorized=False,scope='Kinematic geometry hypotheses in simulation. Quiet approach and retreat use the 36 cm disk with a final explicit folded-body corridor within 0.5 m. Pickup and deposit use a time-unioned 4-band swept volume. The loaded footprint has fixed yaw. Turns, arm dynamics, forces, supported-contact quality and actuation remain unverified.')
    emit(folder/'complete.json',report)
    print('TRANSFER',sid,dict(report['review']),report['steps'],report['counts'],flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve();mode=sys.argv[2]
    for sid in sys.argv[3:]:
        assert sid in ['S%02d'%j for j in range(1,11)]
        if mode=='known':run(dest,sid,R/'known_v1b',R/'v1g01',None)
        elif mode.startswith('prefix_'):
            v=mode.split('_')[1];tag=sid+v;d=R/('v1pick'+tag)
            assert sha(d/'choice.json')==read(d/'complete.json')['policy']
            run(dest,sid,R/('v1plan'+tag),d,read(d/'choice.json')['tag'])
        else:raise ValueError(mode)
