"""Transfer the upright, two-handed chair posture to a new room and task.

Only the original generic joint targets and relative contact offsets are
taken from a verified earlier skill. Object coordinates, occupancy and
task parameters are the independently sealed V1 inputs. Replan after
release from new depth samples.
"""
from pathlib import Path
import os,sys,math
import numpy as np,cv2
from scipy import ndimage as ndi
import planner,staging,refine_exit
from v1_release import R,ROOT,read,sha,emit,table
from v1_upright import load,transform,rot
from v1_robustslide import valid,interp
from v1_case_graph import setup,route
from staging import view,dilated
TID='S10-T02'
def clearance(initial,origin,arm,center,angle,pad=1):
    k=refine_exit.kernel_union('chair_dining',angle,arm)
    if pad:k=ndi.binary_dilation(k,np.ones((2*pad+1,)*2,bool))
    p=tuple(np.rint((np.array(center)[:2]-origin)/.03).astype(int)[::-1])
    return initial&~planner.stamp(initial.shape,k,p)
def replan(plan,layerfile,verification,here):
    assert sha(layerfile)==plan['grid'] and plan['task']==TID
    assert verification['accepted']
    setup()
    x=verification['estimate']
    with np.load(layerfile)as file:base=file['wide'];stow=file['rest'];origin=file['origin']
    def cell(t):return tuple(np.rint((np.asarray(t)[:2]-origin)/.03).astype(int)[::-1])
    mask=clearance(base,origin,stow,x['xy'],x['yaw'])
    start=cell(here);goal=cell(plan['goal']);a=cell(plan['start'])
    eligible=refine_exit.viable(mask,start,goal) and refine_exit.viable(mask,a,goal)
    if not eligible:return dict(found=False,start_ok=mask[start].item(),goal_ok=mask[goal].item(),connected=refine_exit.viable(mask,a,goal))
    return dict(found=True,connected=True,**route(origin,mask,here,plan['goal']))
def component(grid,ref):
    if not grid[ref]:return np.zeros_like(grid)
    v=cv2.connectedComponents(grid.astype('u1'),connectivity=4)[1]
    return v==v[ref]
def pick_turn(s,start,stand,a,b,space):
    m=component(a,s.cell(start)) & component(b,s.cell(stand)) & space
    z=np.argwhere(m);assert len(z),'No upright turn'
    if m[s.cell(start)]:return np.asarray(start)
    width=ndi.distance_transform_edt(m)*.03
    xy=s.origin+.03*z[:,::-1]
    cost=np.linalg.norm(xy-start,axis=1)+np.linalg.norm(xy-stand,axis=1)-3.*np.minimum(width[m],.40)
    return xy[cost.argmin()]
def safe_pose(s,grid,xy,d,dist):
    return valid(grid,interp(s,xy,d,dist))
def path_along(s,grid,p,q):
    x=np.asarray(q)-p
    return safe_pose(s,grid,p,x/max(np.linalg.norm(x),1e-8),np.linalg.norm(x))
def plan(dst,shape,extra=None):
    assert __debug__ and dst.parent==shape.parent==R and not dst.exists()
    skill=read(R/'one_loop01/plan.json')
    meta=read(shape/'summary.json')
    assert meta['demo']==sha(R/'one_loop01/plan.json') and not meta['physical_execution_authorized']
    assert meta['self_intersections']==0 and meta['torque_Nm']<50.
    assert meta['gap']['1']<25. and meta['gap']['-1']>100.
    assert sha(shape/'bands.npz')==meta['envelope'] and meta['origin']==sha(R/'runtime_chair10_01/pose.json')
    eligible=R/'uprightS10a'
    assert read(eligible/'summary.json')['search']==sha(eligible/'proposals.json')
    s,chair,tasks,occ,free,whole,h,measures=load('S10')
    assert h==read(eligible/'summary.json')['perception']
    task=next(t for t in tasks if t['id']==TID)
    start=task['start_position_m'][:2];goal=task['goal_position_m'][:2]
    c=np.asarray(chair.xy)
    assert abs(chair.yaw-90.)<1. and abs(task['start_yaw_rad'])<.0001
    a,contact,approach,d=transform(skill,chair,1,0.)
    assert abs(a-175.)<.01
    with np.load(shape/'bands.npz') as f:turn=f['turn'];arc=f['arc'];extended=f['extended'];rest=f['rest']
    def grid(k):return free&~dilated(occ,k)
    def old(z,k,pad=1):return clearance(z,s.origin,k,c,chair.yaw,pad)
    # Include the release branch's nominal and independently sampled stow envelopes.
    rotatable=old(grid(turn),turn)
    wide=grid(rest)&grid(view('case_handheld',a,'standby'))
    ingress=old(wide,rest)
    native=view('case_handheld',0.,'standby')
    first=old(grid(native),native)
    deploy=old(grid(arc),arc)
    deployed=grid(extended)
    departure=old(deployed,extended,0)
    print('MAP',*[int(t[v])for t,v in [(first,s.cell(start)),(ingress,s.cell(c)),(wide,s.cell(goal)),(deployed,s.cell(approach)),(departure,s.cell(approach)),(deployed,s.cell(contact))]],int(rotatable.sum()),flush=True)
    # Explicitly preserve a continuous pre-contact stand and local withdrawal path.
    original=np.asarray(skill['pre_xy_m'])-skill['expected_center_m']+c
    stands=[original]
    stands+=[np.asarray(e['stand'])for e in read(eligible/'proposals.json') if e['task']==TID and e['sign']==1 and e['turn']==0. and abs(e['shift']-1.65)<1.e-6]
    def ok(p):
        k=s.cell(p)
        return deploy[k] and ingress[k] and path_along(s,departure,p,approach) and path_along(s,ingress,p,approach)
    candidates=[x for x in stands if ok(x)]
    print('STANDS',len(stands),len(candidates),[sum(int(t[s.cell(p)])for p in stands) for t in (deploy,ingress,departure)],flush=True)
    assert candidates,'no candidate for deployment'
    head=component(first,s.cell(start))
    def connected(p):return (component(ingress,s.cell(p))&head&rotatable).any()
    stand=next(p for p in sorted(candidates,key=lambda x:np.linalg.norm(x-original))if connected(p))
    pt=pick_turn(s,start,stand,first,ingress,rotatable)
    print('MANEUVER',round(float(np.linalg.norm(pt-start)),3),round(float(np.linalg.norm(stand-original)),3),flush=True)
    def simple(mask,p,t):
        if np.linalg.norm(np.subtract(t,p))<.001:return dict(length_m=0.,waypoints=[list(p)],path=[list(p)])
        return route(s.origin,mask,p,t)
    r1=simple(first,start,pt);r2=simple(ingress,pt,stand)
    rows=[]
    for distance in np.arange(42,63)*.03:
        ideal=c+d*distance
        clear=safe_pose(s,whole,c,d,distance)
        swept=safe_pose(s,deployed,approach,d,distance+.10)
        accepted=0
        for yaw in [-7.,0.,7.]:
            for miss in [-.06,0.,.06]:
                xy=ideal+d*miss
                mask=clearance(wide,s.origin,rest,xy,chair.yaw+yaw)
                union=component(mask,s.cell(goal))
                if union[s.cell(start)] and union[s.cell(stand)] and whole[s.cell(xy)]:accepted+=1
        rows.append(dict(shift_m=distance,chair_sweep=int(clear),body_sweep=int(swept),post_valid=accepted))
    print('LENGTHS',[(round(r['shift_m'],2),r['chair_sweep'],r['body_sweep'],r['post_valid'])for r in rows[::3]],flush=True)
    good=[r for r in rows if r['chair_sweep']and r['body_sweep']and r['post_valid']==9]
    assert good,'No stable placement'
    accepted=min(good,key=lambda z:abs((extra or 1.65)-z['shift_m']))
    length=accepted['shift_m'];final=c+d*length
    mask=clearance(wide,s.origin,rest,final,chair.yaw)
    assert component(mask,s.cell(goal))[s.cell(stand)]
    r3=route(s.origin,mask,stand,goal)
    dst.mkdir()
    table(dst/'distances.csv',rows)
    np.savez_compressed(dst/'layers.npz',origin=s.origin,first=first,rest=rest,ingress=ingress,rotatable=rotatable,wide=wide,deploy=deploy,deployed=deployed,chair=whole,nominal_exit=mask)
    p=dict(task=TID,sid='S10',key=chair.key,asset=chair.asset,expected_center_m=c,expected_yaw_deg=chair.yaw,
        start=start,goal=goal,start_yaw_rad=task['start_yaw_rad'],pre_xy_m=stand,turn_xy=pt,approach_xy_m=approach,reference_xy_m=contact,
        base_yaw_deg=a,predicted_target_xy=final,estimated_translation_m=length,official_park=chair.park,start_route=r1,dock_route=r2,nominal_exit=r3,
        proposal=skill['proposal'],pitch_delta=skill['pitch_delta'],plan='upright_'+dst.name,holding=accepted,prior=h,observed=measures['O02'],grid=sha(dst/'layers.npz'),envelope=sha(shape/'summary.json'),source=sha(R/'one_loop01/plan.json'),code=sha(Path(__file__)),physical_execution_authorized=False,
        scope='Alternative release on a held-out room inspected during engineering. Measured RGB-D estimate with known mesh and static-map priors. 9 discrete distance and yaw endpoints. No force or hardware acceptance.')
    emit(dst/'plan.json',p)
    print('PLAN',round(length,3),[round(z['length_m'],2)for z in (r1,r2,r3)],len(r1['waypoints']),len(r2['waypoints']),flush=True)
if __name__=='__main__':plan(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),float(sys.argv[3])if len(sys.argv)>3 else None)
