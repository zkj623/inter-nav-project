"""Connect inspection, guided object motion and the next task stage.

The object translates with the robot at a fixed horizontal offset and yaw.
This is a 2-D configuration-space test, not a simulator or a grasp solver.
No reset or return to the task start between moves. Exports no motor commands.
"""
from pathlib import Path
import sys,math,csv,itertools,os,json,hashlib,time
from collections import Counter
import cv2
import numpy as np
from scipy import ndimage as ndi
import planner
if __package__ or Path(__file__).name.startswith('v1_relay'):
    import v1_cpu as core
else:
    import review as core
read=core.read;write=core.write;sha=core.sha
P=.03
def labels(mask):
    return cv2.connectedComponents(mask.astype('u1'),connectivity=4)[1]
def reach(mask,p):
    if not mask[p]:return None
    a=labels(mask);return a==a[p]
def stamp(mask,mesh,xy):
    return planner.stamp(mask.shape,mesh,xy)
def add(a,b):
    return tuple(int(x)+int(y)for x,y in zip(a,b,strict=True))
def good(shape,p):
    return len(p)==2 and 0<=p[0]<shape[0] and 0<=p[1]<shape[1]
def erode_free(blocked,footprint):
    # OpenCV dilation samples source at output position + element offsets.
    # Outside the image is always forbidden, for both objects and base.
    assert footprint.shape[0]%2==1 and footprint.shape[1]%2==1
    return cv2.dilate(blocked.astype('u1'),footprint.astype('u1'),borderType=cv2.BORDER_CONSTANT,borderValue=1)==0
def sample_at_offset(mask,dr):
    # For a prospective item center p, check robot center p+dr.
    y,x=dr
    q=np.roll(mask,(-y,-x),axis=(0,1))
    if y<0:q[:-y]=False
    if y>0:q[-y:]=False
    if x<0:q[:,:-x]=False
    if x>0:q[:,-x:]=False
    return q
def ray(d):
    pts=np.rint(np.linspace([0.,0.],d,4*max(map(abs,d))+1)).astype(int)
    cells=np.unique(np.vstack([pts,np.c_[pts[1:,0],pts[:-1,1]],np.c_[pts[:-1,0],pts[1:,1]]]),axis=0)
    return cells
def ray_mask(d):
    k=np.max(np.abs(d))+1
    m=np.zeros((2*k+1,2*k+1),bool)
    m[tuple((ray(d)+k).T)]=True
    return m
def kernel(f,deg):
    with np.load(f)as z:
        v=z['vertices'].astype(float);t=z['faces']
    a=math.radians(deg);c=math.cos(a);s=math.sin(a)
    v[:,:2]=v[:,:2]@np.array([[c,s],[-s,c]])
    k=int(np.ceil(np.max(np.abs(v[:,:2]))/P))+21
    mask=np.zeros((2*k+1,2*k+1),'u1')
    # Every projected face, including legs and small wheels below the label band.
    for face in np.rint(v[t,:2]/P).astype('i4')+k:cv2.fillConvexPoly(mask,face,1)
    assert np.any(mask)
    r=ndi.distance_transform_edt(mask==0)*P
    ref=planner.kernels(str(f),round(deg,3))['nominal']
    size=max(len(mask),len(ref))
    def pad(x):return np.pad(x,(size-len(x))//2)
    return dict(contact=pad(r<=.05),solid=pad(mask>0),walk=pad(r<=.36)|pad(ref),sweep=pad(r<=.05))
def landing_envelope(f,yaw,mid):
    # A single planned departure must cover the union of all 27 discrete outcomes.
    shifted=[kernel(f,(yaw+i)%360.)for i in (-3.,3.)]
    group=shifted+[mid]
    n=max(k['walk'].shape[0]for k in group)
    def wide(key):
        u=np.logical_or.reduce([np.pad(k[key],(n-len(k[key]))//2)for k in group])
        return cv2.dilate(u.astype('u1'),np.ones((3,3),'u1'))>0
    return dict(contact=wide('contact'),walk=wide('walk'))
def offsets():
    for radius in [.72,.84,.60,.96]:
        for k in [0,8,4,12,2,6,10,14,1,3,5,7,9,11,13,15]:
            a=k*math.pi/8
            yield tuple(np.rint(np.array([math.sin(a),math.cos(a)])*radius/P).astype(int).tolist())
def route(s,mask,a,b):
    length,path=planner.shortest_route(mask,a,b)
    assert path is not None and tuple(path[0])==a and tuple(path[-1])==b
    return dict(cells=path.tolist(),distance_m=length)
def points(s,a):
    return s.world(a).round(6).tolist()
class Search:
    def __init__(self,room,budget=56):
        req=read(room/'request.json');obs=read(room/'estimates.json')
        core.allowed(req);core.allowed(obs)
        assert req['scene']==obs['scene']==room.name and set(obs['measurements'])=={o['key']for o in req['inventory']}
        self.s,hidden,self.blocked,dist=core.construct(room,req,obs)
        self.hidden=set(hidden)
        self.keys={v.key:j for j,v in enumerate(self.s.items)}
        self.origin=[self.s.cell(o.xy)for o in self.s.items]
        self.markers=[self.s.cell(o.park)for o in self.s.items]
        self.kernel=[kernel(room.parents[1]/'object_assets'/(o.asset+'.npz'),o.yaw)for o in self.s.items]
        self.landed=[landing_envelope(room.parents[1]/'object_assets'/(o.asset+'.npz'),o.yaw,k) for o,k in zip(self.s.items,self.kernel)]
        self.floor=(dist>.36)&self.s.base['nominal']
        self.sight=dist<=.06
        self.budget=budget
        self.memo={}
        self.wall_bound=ndi.distance_transform_edt(~self.blocked)*P
        self.axes=list(offsets())
    def rest(self,state,without=-1):
        walk=self.floor.copy();eye=self.sight.copy();occ=self.blocked.copy()
        for j,p in enumerate(state):
            if j==without:continue
            k=self.kernel[j] if p==self.origin[j] else self.landed[j]
            walk&=~stamp(walk,k['walk'],p)
            eye|=stamp(eye,k['contact'],p)
            # Conservative 5 cm buffer on each side between objects.
            occ|=stamp(occ,k['contact'],p)
        return walk,eye,occ
    def transport(self,state,j):
        key=(tuple(state),j)
        if key in self.memo:return self.memo[key]
        base,eye,others=self.rest(state,j)
        move=erode_free(others,self.kernel[j]['sweep'])
        land=erode_free(others,self.landed[j]['contact'])
        z=(base,eye,move,land)
        if len(self.memo)>16:self.memo.pop(next(iter(self.memo)))
        self.memo[key]=z;return z
    def candidates(self,p,marker,mask,shift):
        # Original marker is tried separately. Alternatives are sampled at
        # fixed resolution and selected by travel, clearance and marker cost.
        if not shift:
            return [marker]if mask[marker] else []
        # A 9 cm lattice around the object plus 6 cm close to the marker.
        near=[]
        for center,r,h in [(p,63,3),(marker,18,2)]:
            pts=np.mgrid[-r:r+1:h,-r:r+1:h].reshape(2,-1).T+center
            pts=pts[((pts>=0)&(pts<mask.shape)).all(axis=1)]
            near.append(pts[mask[tuple(pts.T)]])
        pts=np.unique(np.vstack(near),axis=0)
        trip=np.linalg.norm(pts-p,axis=1)*P
        park=np.linalg.norm(pts-marker,axis=1)*P
        good=(trip>=.09-1e-8)&((trip<=1.9)|(park<=.54))
        ok=pts[good]
        cost=trip[good]+.08*park[good]-.25*np.minimum(self.wall_bound[tuple(ok.T)],.5)
        if not len(ok):return []
        best=ok[np.argsort(cost,kind='stable')]
        # Spread early samples across directions and retain later shells.
        cells=[];seen=set()
        for q in best:
            sector=tuple(np.rint((q-p)/5.).astype(int))
            if sector in seen:continue
            cells.append(tuple(q.tolist()));seen.add(sector)
        first=[marker] if mask[marker] else []
        return first+[c for c in cells if c!=marker]
    def dense(self,state,robot,j,future):
        # Recover narrow contact corridors missed by regularly spaced offsets.
        # Only entered after the primary search fails. The geometry, observation
        # budget, chosen objects and uncertainty envelope stay fixed.
        start=state[j]
        base,eye,swept,land=self.transport(state,j)
        if not swept[start]:return
        initial=reach(self.rest(state)[0],robot)
        if initial is None:return
        relaxed=self.floor.copy()
        for k,h in enumerate(state):
            if k==j or k in future:continue
            f=(self.kernel if h==self.origin[k] else self.landed)[k]['walk']
            relaxed&=~stamp(relaxed,f,h)
        connected=reach(relaxed,self.a)
        if connected is None or not connected[self.g]:return
        profile=self.landed[j]['walk']
        mid=np.array(profile.shape)//2
        offsets=[]
        for d in np.mgrid[-34:35,-34:35].reshape(2,-1).T:
            dist=np.linalg.norm(d)*P
            if not .52<=dist<=1.02:continue
            t=tuple(d.tolist());p=add(start,t)
            if not good(base.shape,p) or not initial[p]:continue
            if good(profile.shape,mid+d) and profile[tuple(mid+d)]:continue
            if eye[tuple((ray(t)+start).T)].any():continue
            score=abs(.72-dist)+.03*P*math.dist(p,robot)
            offsets.append((score,t,p))
        self.count['dense_dock_options']+=len(offsets)
        # Keep diverse bearings first, then evaluate every remaining offset.
        first=[];rest=[];bins=set()
        for entry in sorted(offsets):
            _,t,p=entry
            group=(round(math.atan2(*t)*36/math.pi),round(math.hypot(*t)/4.))
            (first if group not in bins else rest).append(entry)
            bins.add(group)
        if not offsets:return
        # A candidate that leaves a known free path untouched satisfies the
        # start-goal part, but still must work from the actual release pose.
        _,path=planner.shortest_route(relaxed,self.a,self.g)
        ref=np.zeros_like(base);ref[tuple(path.T)]=True
        clear_path=erode_free(ref,profile)
        condition=land&swept
        yy,xx=np.indices(condition.shape)
        trip=np.hypot(yy-start[0],xx-start[1])*P
        marker=self.markers[j]
        cost=trip+.03*P*np.hypot(yy-marker[0],xx-marker[1])-.10*np.minimum(.8,self.wall_bound)
        condition&=trip>=.09-1e-8
        # A placed item cannot cover the original start or goal.
        guard=np.zeros_like(base);guard[self.a]=True;guard[self.g]=True
        condition&=erode_free(guard,profile)
        inv=np.zeros_like(condition)
        self.count['dense_searched']+=1
        done=0;local_tests=0;seen=[]
        # Keep probing documented as a bounded search rather than asserting
        # optimality when no combination is found.
        for order,(_,d,p) in enumerate(first+rest):
            if order>=480 or local_tests>5000:
                self.count['dense_cap']+=1;return
            plane=swept&sample_at_offset(base,d)&erode_free(eye,ray_mask(d))
            live=reach(plane,start)
            if live is None:continue
            ok=condition&live&~inv
            targets=np.argwhere(ok)
            if not len(targets):continue
            ids=tuple(targets.T)
            # Scan clear reference candidates, then all alternatives through
            # the connectivity oracle of this particular projected map.
            priorities=cost[ids]+np.where(clear_path[ids],0.,.25)
            for i in np.argsort(priorities,kind='stable'):
                end=tuple(targets[i].tolist());last=add(end,d)
                if any(math.dist(end,h)<4. for h in seen):continue
                local_tests+=1
                if local_tests>5000:
                    self.count['dense_cap']+=1;return
                after=relaxed & ~stamp(relaxed,profile,end)
                if not after[last]:continue
                if not clear_path[end]:
                    connected=reach(after,self.g)
                    if connected is None or not connected[self.a]:
                        inv[end]=True
                        continue
                    if not connected[last]:continue
                else:
                    connected=reach(after,self.g)
                    if connected is None or not connected[last]:continue
                self.count['dense_found']+=1
                yield dict(j=j,d=d,pre=p,post=last,end=end)
                done+=1;seen.append(end)
                if done>=8:return
                if future:break
    def locked(self,state,robot,j,future,shift):
        yield from self.regular(state,robot,j,future,shift)
        if shift:yield from self.dense(state,robot,j,future)
    def regular(self,state,robot,j,future,shift):
        final=not future
        start=state[j]
        base,eye,swept,land=self.transport(state,j)
        pre=self.rest(state)[0]
        current=reach(pre,robot)
        if current is None:self.count['base_unavailable']+=1;return
        if not swept[start]:self.count['object_margin']+=1;return
        # Necessary condition: even deleting all remaining movable objects
        # must leave the final goal connected after the proposed placement.
        # This optimistic screen can only veto a candidate. All stages still
        # use the real obstacle set when transporting or entering.
        relaxed=base
        if not final:
            relaxed=self.floor.copy()
            for m,xy in enumerate(state):
                if m!=j and m not in future:
                    k=self.kernel[m] if xy==self.origin[m] else self.landed[m]
                    relaxed &= ~stamp(relaxed,k['walk'],xy)
        if not (relaxed[self.g] and relaxed[self.a]):
            self.count['end_fixed']+=1;return
        leg=reach(relaxed,self.g)
        if not leg[self.a]:self.count['disconnected_without_item']+=1;return
        usable=[]
        for delta in self.axes:
            p=add(start,delta)
            if not good(base.shape,p) or not current[p]:continue
            line=ray(delta)+start
            if eye[tuple(line.T)].any():continue
            mid=np.array(self.kernel[j]['walk'].shape)//2+delta
            if good(self.kernel[j]['walk'].shape,mid) and self.kernel[j]['walk'][tuple(mid)]:continue
            score=.15*math.dist(p,robot)*P+abs(.72-math.hypot(*delta)*P)
            usable.append((score,delta,p))
        if not usable:self.count['cannot_approach']+=1;return
        targets=self.candidates(start,self.markers[j],swept&land,shift)
        if not targets:self.count['no_drop']+=1;return
        done=0
        def translated(d):
            return swept & sample_at_offset(base,d) & erode_free(eye,ray_mask(d))
        # Cache successful and failed component tests across candidate landings.
        shared={}
        attempts=0
        for end in targets:
            if attempts>=360 and shift:break
            attempts+=1
            if start==end:continue
            block=stamp(base,self.landed[j]['walk'],end)
            free=base&~block
            optimistic=relaxed&~block
            if not optimistic[self.a] or not optimistic[self.g]:continue
            after=reach(optimistic,self.g)
            if not after[self.a]:
                self.count['early_reject']+=1
                continue
            for _,d,p in sorted(usable):
                last=add(end,d)
                if not good(free.shape,last) or not free[last] or not after[last]:continue
                if d not in shared:
                    plane=translated(d);shared[d]=reach(plane,start)
                if shared[d] is None or not shared[d][end]:continue
                self.count['projected_option']+=1
                yield dict(j=j,d=d,pre=p,post=last,end=end)
                done+=1
                if done>=3 and not shift:return
                if done>=8:return
                if shift:break
        if done==0:self.count['no_connected_landing']+=1
    def expand(self,state,robot,remaining,shift):
        if not remaining:
            self.count['trial_exit']+=1
            mask=self.rest(state)[0];end=reach(mask,self.g)
            return []if end is not None and end[robot] and end[self.a]else None
        if self.attempt>=self.budget:
            self.count['search_cap']+=1;return None
        self.attempt+=1;j=remaining[0]
        assert j not in self.hidden and state[j]==self.origin[j]
        for q in self.locked(state,robot,j,remaining[1:],shift):
            next_state=state[:];next_state[j]=q['end']
            tail=self.expand(next_state,q['post'],remaining[1:],shift)
            if tail is not None:return [q]+tail
        return None
    def serialize(self,sequence):
        state=self.origin[:];robot=self.a;out=[];s=self.s;walk=0.;loaded=0.
        for r in sequence:
            j=r['j'];d=r['d'];start=state[j];item=s.items[j]
            p=r['pre'];end=r['end']
            entry=route(s,self.rest(state)[0],robot,p)
            free,sight,move,land=self.transport(state,j)
            fixed=move&sample_at_offset(free,d)&erode_free(sight,ray_mask(d))
            drag=route(s,fixed,start,end)
            assert add(end,d)==r['post'] and add(start,d)==p
            centers=np.array(drag['cells'])+d
            walk+=entry['distance_m'];loaded+=drag['distance_m']
            direction=-np.array(d[::-1])
            out.append(dict(asset=item.asset,key=item.key,initial_cell=start,initial_m=points(s,start),estimated_xy_m=list(item.xy),yaw_deg=item.yaw,nominal_marker_m=list(item.park),marker_cell=self.markers[j],landing_cell=end,marker_error_m=math.dist(item.park,s.world(end)),same_marker_cell=end==self.markers[j],entry=entry,offset_rc=d,base_yaw_rad=math.atan2(*direction[::-1]),base_coupled_cells=centers,object=drag,authorized=False))
            robot=r['post'];state[j]=end
        exit=route(s,self.rest(state)[0],robot,self.g)
        open_path=route(s,self.rest(state)[0],self.a,self.g)
        walk+=exit['distance_m']
        return dict(stages=out,exit=exit,after_from_start=open_path,whole_base_m=walk+loaded,coupled_m=loaded,off_marker=sum(not v['same_marker_cell']for v in out),authorized=False)
    def solve(self,t,selection):
        self.a=self.s.cell(t['start_position_m']);self.g=self.s.cell(t['goal_position_m'])
        order=[self.keys[v] for v in selection]
        assert len(set(order))==len(order) and not self.hidden.intersection(order)
        self.count=Counter();answer=None;result='hold';old=[]
        for mode in (['direct']if not order else ['fixed','reorder','nearby']):
            self.attempt=0
            choices=[tuple(order)] if mode in ('direct','fixed') else list(itertools.permutations(order))
            if mode=='reorder':choices=choices[1:]
            for perm in choices:
                seq=self.expand(self.origin[:],self.a,list(perm),mode=='nearby')
                old.append(dict(kind=mode,order=[self.s.items[j].key for j in perm],feasible=seq is not None))
                if seq is not None:
                    answer=self.serialize(seq)
                    result=mode
                    break
            if answer is not None:break
        return dict(task=t['id'],frame='integer row, column. World XY = origin + 0.03 * [column,row], metres.',origin=self.s.origin,start=self.a,goal=self.g,original_selection=selection,stage_count=len(order),kind=result,attempts=old,diagnostic=self.count,plan=answer,physical_execution_authorized=False,scope='Projected robot disk plus fixed offset, translating all-height object and narrow line of sight. Orientation is fixed during each move. No grasp, turn, wheel, vertical motion, force, loading or stability proof. No physical execution. Every release tests 9 translations around planned landing, 3 cm grid, and -3, 0 and 3 degrees together. Alternative placements are outside the original benchmark.')
def batch(inputs,base,dst,sids):
    assert __debug__ and not dst.exists() and dst.parent.is_dir()
    if os.name=='posix':core.checked(dst.parent.stat().st_dev!=os.stat('/').st_dev,'requires a data drive')
    if os.name=='nt':core.checked(dst.drive.lower()!=os.environ.get('SystemDrive','C:').lower(),'requires a data drive')
    archive=read(base/'summary.json')
    core.allowed(archive)
    if (inputs.parent/'inputs.sha256.json').is_file():
        for name,signature in read(inputs.parent/'inputs.sha256.json').items():
            assert sha(inputs/name)==signature
    jobs={};rows=[];details={}
    dst.mkdir()
    for sid in sids:
        assert sid in ['S%02d'%i for i in range(1,11)]
        room=inputs/'rooms'/sid
        problem=Search(room)
        for t in read(room/'request.json')['tasks']:
            key=t['id'];src=base/'tasks'/(key+'.json');p=read(src)
            assert sha(src)==archive['files']['tasks/'+src.name] and p['task']==key and p['scene']==sid
            core.allowed(p)
            old=p['nominal_after_parking']
            assert old['route'] and old['goal']==t['goal_position_m'] and old['start']==t['start_position_m']
            z=problem.solve(t,old['selected'])
            z.update(selection_source=sha(src),static=sha(room/'static.npz'),estimates=sha(room/'estimates.json'),requested=sha(room/'request.json'))
            target=dst/'tasks'/(key+'.json');write(target,z)
            jobs[key]=sha(target)
            chosen=z['plan'];kind=z['kind'];count=z['stage_count']
            review=p['interaction_review'];guard=bool(p['clearance_after_parking']['route'])
            steps=review['stages'];released=int(not bool(review['issues']))
            stages=chosen['stages'] if chosen else []
            rows.append(dict(task=key,n=count,selected='|'.join(old['selected']),guard=int(guard),old_station_and_place=released,old_issues='|'.join(review['issues']),held=int(not chosen),kind=kind,order='|'.join(v['key'] for v in stages),fixed=int(kind=='fixed'),same_marker=int(kind in ('fixed','reorder')),exists=int(bool(chosen)),off_marker=chosen and chosen['off_marker'],coupled_m=chosen and chosen['coupled_m'],whole_m=chosen and chosen['whole_base_m'],trials=len(z['attempts']),dropped=int(z['diagnostic']['search_cap']>0 or z['diagnostic']['dense_cap']>0),reason=max(z['diagnostic'],key=z['diagnostic'].get)if not chosen and z['diagnostic']else'',authorized=0))
            print('RELAY',key,count,kind,len(z['attempts']),rows[-1]['reason'],flush=True)
    with (dst/'tasks.csv').open('x',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for n in ['all','interaction',0,1,2,3]:
        q=[z for z in rows if n=='all'or (n=='interaction'and z['n']>0)or n==z['n']]
        details[str(n)]=dict(n=len(q),**{k:sum(r[k]for r in q)for k in ('fixed','same_marker','exists','dropped','old_station_and_place','guard')},kinds=Counter(r['kind']for r in q))
    write(dst/'summary.json',dict(rooms=sids,hashes=jobs,baseline=sha(base/'summary.json'),table=sha(dst/'tasks.csv'),code=sha(Path(__file__)),stats=details,physical_execution_authorized=False))
    print('RESULT',details['interaction'],flush=True)
if __name__=='__main__':batch(*(Path(x).resolve()for x in sys.argv[1:4]),sys.argv[4:]or ['S%02d'%i for i in range(1,11)])
