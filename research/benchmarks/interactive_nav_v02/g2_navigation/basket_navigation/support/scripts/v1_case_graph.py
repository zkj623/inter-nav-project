"""Map and demonstration screens for the S04 portable case in G2 V1.

Keep the altered release goal, room prior, docking hypothesis and uncertainty
visible. The geometry output is a review packet, not a controller command.
"""
from pathlib import Path
import os,sys,math
import numpy as np
import planner,staging,refine_exit
from scipy import ndimage as ndi
from staging import view,LIB,dilated
from v1_release import R,ROOT,read,sha,emit
from v1_guard import view as problem
from v1_transport import Transfer
from v1_robustslide import valid
from v1_checked import select_pitch
from perception import rotation
TID='S04-T07'
def route(origin,grid,start,goal):
    region=grid.copy()
    def cell(q):return tuple(np.rint((np.array(q)[:2]-origin)/.03).astype(int)[::-1])
    a,b=cell(start),cell(goal)
    assert refine_exit.viable(region,a,b)
    path,step,margin=refine_exit.weight_route(region,a,b)
    assert valid(region,path)
    def xy(points):return (origin+.03*np.asarray(points)[:,::-1]).round(6)
    way=xy(step)
    way[0]=start[:2];way[-1]=goal[:2]
    # Preserve every supercover cell, including when replacing rounded
    # endpoints by exact docking centers.
    def safe(q,s):
        n=max(3,math.ceil(math.dist(q,s)/.0025)+1)
        line=np.linspace(q,s,n)
        return valid(grid,[cell(x) for x in line])
    for i in (0,-1):
        if not safe(way[i],way[1 if i==0 else -2]):
            way=np.insert(way,1 if i==0 else len(way)-1,xy(step)[i],axis=0)
    assert all(safe(q,s) for q,s in zip(way,way[1:]))
    return dict(length_m=float(np.linalg.norm(np.diff(way,axis=0),axis=1).sum()),path=xy(path).tolist(),waypoints=way.tolist(),margin_m=margin)
def setup():
    select_pitch(dict(resolution=.03))
    refine_exit.R=staging.R=planner.R
    for f in (staging.view,staging.obstacle):f.cache_clear()
def compute(base,origin,asset,angle,xy,yaw,start,goal):
    setup()
    stow=view(asset,angle,'standby')
    shape=refine_exit.kernel_union(asset,yaw,stow)
    target=tuple(np.rint((np.asarray(xy)-origin)/.03).astype(int)[::-1])
    reserve=ndi.binary_dilation(shape,np.ones((3,3),bool))
    map0=base&~planner.stamp(base.shape,shape,target)
    grid=base&~planner.stamp(base.shape,reserve,target)
    a,b=(tuple(np.rint((np.asarray(y)[:2]-origin)/.03).astype(int)[::-1])for y in (start,goal))
    return grid,dict(start=bool(grid[a]),end=bool(grid[b]),nominal=refine_exit.viable(map0,a,b),guarded=refine_exit.viable(grid,a,b))
def replan(plan,where,obs,base):
    assert sha(where)==plan['grid'] and obs['accepted']
    with np.load(where) as z:room=z['stowed'];origin=z['origin']
    new=obs['estimate'];asset=plan['asset'];assert new['asset']==asset
    grid,q=compute(room,origin,asset,plan['pick']['base_yaw_deg'],new['xy'],new['yaw'],base,plan['goal'])
    if not q['guarded']:return dict(found=False,checks=q)
    return dict(found=True,checks=q,**route(origin,grid,base,plan['goal']))
def design(dest,mode='known',study='v1stable01'):
    assert dest.parent==R and not dest.exists() and __debug__
    assert study.startswith('v1stable') and Path(study).name==study
    sid=TID[:3];tid=TID;measures={}
    if mode=='known':folder=R/'known_v1b';tag=None
    else:
        assert mode=='c'
        key=sid+mode;folder=R/('v1plan'+key)
        choose=R/('v1pick'+key)
        assert sha(choose/'choice.json')==read(choose/'complete.json')['policy']
        tag=read(choose/'choice.json')['tag']
        measures=read(folder/'fusion'/(tag+'.json'))['measurements']
    data,s,slots,h=problem(sid,folder,tag)
    layout=read(R/study/'summary.json')
    f=R/study/(tid+'.json');meta=read(f)
    assert layout['mode']==mode and layout['outputs'][tid]==sha(f) and h==meta['source']
    assert not meta['physical_execution_authorized'] and layout['code']==sha(ROOT/'scripts/v1_stable_drop.py')
    task=next(z for z in data['tasks'] if z['id']==tid);source=slots[tid]
    assert not source['physical_execution_authorized'] and source['selected']==['O02'] and source['route']
    if tag:assert measures['O02']['supported'] and measures['O02']['seen']>=2 and measures['O02']['fit_mm']<6.
    trial=meta['choices'][-1];d=trial['proposal']
    assert trial['hypothesis']=='primary' and d and not d['authorized'] and d['verified']['transfer'] and d['after_27_states']
    assert d['start']==task['start_position_m'] and d['goal']==task['goal_position_m']
    j=next(j for j,k in enumerate(s.items) if k.key=='O02')
    obj=s.items[j];assert obj.asset=='case_handheld' and math.dist(obj.xy,d['source_xy'])<1e-7
    q=d['verified'];a=q['base_yaw_deg']
    assert abs((a-math.degrees(task['start_yaw_rad'])+180)%360.-180)<1.
    setup()
    check=Transfer(sid,s,measures)
    occ,free=check.context((),j)
    stow=view(obj.asset,a,'standby')
    wide=free&~dilated(occ,stow)
    load=free&~dilated(occ,view(obj.asset,a,'hold'))
    pick=q['pick']['base_xy'];place=q['place']['base_xy'];start=d['start'][:2];goal=d['goal'][:2]
    before,b1=compute(wide,s.origin,obj.asset,a,obj.xy,obj.yaw,start,pick)
    after,b2=compute(wide,s.origin,obj.asset,a,d['alternate_xy'],obj.yaw,place,goal)
    assert np.linalg.norm(np.subtract(pick,place)-np.subtract(obj.xy,d['alternate_xy']))<1.e-6
    print('LINKS',mode,b1,b2,'loaded-margin',q['margin_cell'],flush=True)
    if not b1['guarded'] or not b2['guarded']:raise RuntimeError('One-cell folded-body release or ingress hold')
    pre=route(s.origin,before,start,pick)
    post=route(s.origin,after,place,goal)
    carry=route(s.origin,ndi.binary_erosion(load,planner.FOUR) if q['margin_cell'] else load,pick,place)
    dest.mkdir()
    np.savez_compressed(dest/'layers.npz',origin=s.origin,resolution=.03,before=before,after=after,stowed=wide,loaded=load)
    plan=dict(task=tid,instance=obj.key,asset=obj.asset,goal=goal,start=start,yaw_rad=task['start_yaw_rad'],mode=mode,source=h,study=sha(f),profile=sha(R/'sweeps01/library.json'),grid=sha(dest/'layers.npz'),station=tag,observed=measures.get('O02'),pick=dict(pick_xy=pick,base_yaw_deg=a,object_yaw_deg=obj.yaw,object_xy=list(obj.xy)),alternative=dict(found=True,drop_base_xy_m=place,drop_object_xy_m=d['alternate_xy'],official_marker=d['official_xy'],different_from_marker_m=d['different_from_marker_m'],guarded=True),ingress=pre,departure=post,carry=carry,checks=[b1,b2],physical_execution_authorized=False,scope='Simulation candidate. Fixed grasp replay, upper-layer route validation and alternative placement. Online confirmation required. Published marker not reached.')
    emit(dest/'plan.json',plan)
    print('PHYSICAL CANDIDATE',tid,mode,[round(x['length_m'],4) for x in [pre,carry,post]],[len(x['waypoints']) for x in [pre,carry,post]],flush=True)
if __name__=='__main__':design(Path(sys.argv[1]).resolve(),*sys.argv[2:])
