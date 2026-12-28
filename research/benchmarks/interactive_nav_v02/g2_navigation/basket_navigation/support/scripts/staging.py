"""Full-body high-level screening under the fixed-grasp and fixed-yaw hypothesis.
The output never authorizes an actual grasp. 'reverse' is a hypothesis that must
be confirmed (appearance, contact geometry, IK), not a symmetry assumption.
"""
from pathlib import Path
import sys,os,json,csv,itertools
import numpy as np,cv2
from scipy.signal import fftconvolve
from scipy import ndimage as ndi
from functools import lru_cache
from planner import Instance,Scene,stamp,R,FOUR,shortest_route
from perception import rotation
ROOT=Path(os.environ['ROOT']);LIB=Path(os.environ['G2_MODEL_ROOT'])/'object_assets'
FIX=Path(os.environ['BENCH'])/'fixtures'
PROFILES=Path(os.environ.get('G2_SWEEPS',ROOT/'results/sweeps01'))
@lru_cache(None)
def library():return json.loads((PROFILES/'library.json').read_text())
@lru_cache(512)
def view(asset,yaw,what):
    with np.load(PROFILES/(asset+'.npz')) as p:
        a=p[what]
    ratio=library()['pitch_m']/R
    c=int(np.ceil((a.shape[-1]//2)*ratio))+3
    out=np.zeros((4,2*c+1,2*c+1),np.uint8)
    for k,mask in enumerate(a):
        xy=np.argwhere(mask)[:,::-1].astype(float)-mask.shape[0]//2
        xy=np.rint((xy@rotation(yaw)[:2,:2].T)*ratio).astype(int)+c
        out[k,xy[:,1],xy[:,0]]=1
    return out
@lru_cache(128)
def obstacle(asset,yaw):
    # Conservative projection of triangles spanning a height band.
    with np.load(LIB/(asset+'.npz')) as d:tri=(d['vertices']@rotation(yaw).T)[d['faces']]
    tri[:,:,2]+=.015
    c=50;img=np.zeros((4,2*c+1,2*c+1),np.uint8)
    for i,(a,b) in enumerate(library()['limits']):
        cover=(tri[:,:,2].min(1)<=b)&(tri[:,:,2].max(1)>=a)
        xy=np.rint(tri[cover,:,:2]/R).astype('i4')+c
        if xy.size:assert xy.min()>=0 and xy.max()<2*c+1
        for part in xy:cv2.fillConvexPoly(img[i],part,1)
    return img
def dilated(blocked,filter_mask):
    # At translation 't' sum obstacles[t + offset] over footprint offsets.
    ans=np.zeros(blocked.shape[1:],bool)
    for band,m in zip(blocked,filter_mask):
        if m.any():
            # Beyond map bounds is unknown, hence occupied.
            pad=m.shape[0]//2
            corr=fftconvolve(np.pad(band.astype('f4'),pad,constant_values=1),m[::-1,::-1].astype('f4'),mode='valid')
            ans |= corr>.5
    return ans
def overlap(bands,mask,cell):
    y,x=cell;c=mask.shape[-1]//2
    sub=bands[:,max(y-c,0):y+c+1,max(x-c,0):x+c+1]
    if sub.shape!=mask.shape:
        b=np.pad(bands,((0,0),(c,c),(c,c)),constant_values=True)
        sub=b[:,y:y+2*c+1,x:x+2*c+1]
    return [int(x) for x in (sub.astype(bool)&mask.astype(bool)).sum((1,2))]
def freeze(key):return tuple(sorted(key))
class Staging:
    def __init__(self,scene,maps):
        self.scene=scene
        assert np.allclose(maps['origin'],scene.origin) and abs(float(maps['resolution'])-R)<1e-7
        assert np.allclose(maps['band_limits'],library()['limits'])
        self.static=maps['obstacle_bands'].astype(bool)
        self.others=[]
        self.cache={}
        for it in scene.items:
            t=obstacle(it.asset,round(it.yaw,3))
            self.others.append([np.stack([stamp(self.static.shape[1:],band,scene.cell(loc)) for band in t]) for loc in (it.xy,it.park)])
    def context(self,previous,i):
        key=freeze(previous),i
        if key in self.cache:return self.cache[key]
        occ=self.static.copy()
        free=self.scene.base['nominal'].copy()
        for j in range(len(self.others)):
            if j==i:continue
            parked=int(j in previous)
            occ |= self.others[j][parked]
            free &= ~self.scene.masks[j][parked]['nominal']
        self.cache[key]=(occ,free)
        return occ,free
    def test(self,previous,i,angle,show_path=False):
        scene=self.scene;o=scene.items[i]
        a=o.asset
        info=library()['assets'][a]
        offset=rotation(angle)[:2,:2]@np.array(info['xy'])
        pick=np.array(o.xy)-offset
        park=np.array(o.park)-offset
        answer=dict(base_yaw_deg=float(angle%360),pick_xy=pick.tolist(),place_xy=park.tolist(),angle_source='relative to logged demonstration')
        try:p=scene.cell(pick);g=scene.cell(park)
        except ValueError:
            answer['outside_map']=True
            return answer
        occ,free=self.context(previous,i)
        stow=view(a,angle,'standby')
        sweep=view(a,angle,'swept')
        hold=view(a,angle,'hold')
        # The target is present at arrival, absent as an external obstacle in the sweep.
        arrival=overlap(occ|self.others[i][0],stow,p)
        grasp=overlap(occ,sweep,p);place=overlap(occ,sweep,g)
        answer.update(standby_hits=arrival,pick_sweep_hits=grasp,place_sweep_hits=place,
            pick_base_clear=bool(free[p]),place_base_clear=bool(free[g]),
            standby_clear=bool(free[p] and not any(arrival)),pick_clear=bool(free[p] and not any(grasp)),
            place_clear=bool(free[g] and not any(place)),hold_path=False,hold_clear_25mm=False)
        if answer['pick_clear'] and answer['place_clear']:
            room=free&~dilated(occ,hold)
            assert bool(room[p] and room[g])
            tags=ndi.label(room,FOUR)[0]
            answer['hold_path']=bool(tags[p] and tags[p]==tags[g])
            if answer['hold_path']:
                padded=ndi.binary_erosion(room,structure=FOUR)
                tags2=ndi.label(padded,FOUR)[0]
                answer['hold_clear_25mm']=bool(tags2[p] and tags2[p]==tags2[g])
                if show_path:
                    d,path=shortest_route(padded if answer['hold_clear_25mm'] else room,p,g)
                    answer['hold_path_m']=d
                    answer['hold_xy_m']=scene.world(path).round(4).tolist()
        return answer
    def candidates(self,previous,i,start,angles=None,show_path=False):
        scene=self.scene;o=scene.items[i]
        info=library()['assets'].get(o.asset)
        if info is None:return []
        angles=angles if angles is not None else [o.yaw,(o.yaw+180)%360]
        out=[]
        for ix,oy in enumerate(angles):
            deg=round((oy-info['yaw'])%360.,3)
            key=(freeze(previous),i,deg,show_path)
            if key not in self.cache:self.cache[key]=self.test(previous,i,deg,show_path)
            r=self.cache[key].copy()
            r['hypothesis']=ix;r['object_yaw_deg']=float(oy)
            r['arrival_connected']=False
            r['pick_screen']=False;r['transfer_screen']=False
            if not r.get('outside_map'):
                pick=scene.cell(r['pick_xy'])
                r['arrival_connected']=bool(scene.connects(previous,start,pick))
                r['pick_screen']=r['arrival_connected'] and r['standby_clear'] and r['pick_clear']
                r['transfer_screen']=r['pick_screen'] and r['place_clear'] and r['hold_path']
            out.append(r)
        return out
def test_all(out,plans):
    from evaluate_plans import load_scene
    from pose_eval import write_csv
    out.mkdir(parents=True,exist_ok=False)
    rows=[];tasks=[]
    for si in range(1,11):
        sid='S%02d'%si
        data,obj,static=load_scene(sid);scene=Scene(static,obj,LIB)
        with np.load(FIX/'fine_maps'/(sid+'.npz')) as mp:
            body=Staging(scene,mp)
        for t in data['tasks']:
            plan=json.loads((plans/(t['id']+'.json')).read_text())['nominal']
            s=scene.cell(t['start_position_m'][:2]);cur=s;prev=[];decisions=[]
            for i in plan['ids']:
                it=obj[i];cands=body.candidates(prev,i,cur,show_path=True)
                decisions.append(dict(instance=it.key,asset=it.asset,candidates=cands))
                row=dict(task=t['id'],instance=it.key,asset=it.asset,profile=int(bool(cands)),prior='|'.join(obj[j].key for j in prev))
                if cands:
                    for k in ['arrival_connected','standby_clear','pick_clear','place_clear','pick_screen','hold_path','transfer_screen','hold_clear_25mm']:
                        row[k]=int(cands[0].get(k,False))
                        row['any_'+k]=int(any(c.get(k,False) for c in cands))
                    row['arrival_arm_conflict']=int(cands[0]['arrival_connected'] and cands[0].get('standby_clear',False) and not cands[0].get('pick_clear',False))
                    for action in ['pick','place']:
                        row[action+'_bands']='|'.join(map(str,cands[0].get(action+'_sweep_hits',[])))
                rows.append(row)
                # Independent per-step screen conditional on the previous objects already parked.
                prev.append(i)
            tasks.append(dict(task=t['id'],total=len(decisions),covered=int(all(v['candidates'] for v in decisions)),first_pose=int(all(v['candidates'] and v['candidates'][0]['transfer_screen'] for v in decisions)),either_pose=int(all(any(c['transfer_screen'] for c in v['candidates']) for v in decisions))))
            (out/(t['id']+'.json')).write_text(json.dumps(decisions,indent=2))
        print('screened',sid,len(rows),flush=True)
    write_csv(out/'moves.csv',rows);write_csv(out/'tasks.csv',tasks)
    ok=[r for r in rows if r['profile']]
    keys=[k for k in ok[0] if k not in ['asset','task','instance','profile','prior','pick_bands','place_bands']]
    summary=dict(moves=len(rows),profiles=len(ok),unique_instances=len({(r['task'][:3],r['instance']) for r in ok}),checks={k:sum(r[k] for r in ok) for k in keys},tasks_with_actions=sum(t['total']>0 for t in tasks),complete_actions={k:sum(t[k] for t in tasks if t['total']) for k in ['covered','first_pose','either_pose']},scope='Fixed yaw. Conservative sampled link projections. Conditional on previous parking and original start component. Independent geometric vetoes only. Reversed object yaw is a hypothesis, requiring confirmation and new contact/IK checks. No transition from high to low, dynamics, placement, or post-drop retreat is certified.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':test_all(Path(sys.argv[1]),Path(sys.argv[2]))
