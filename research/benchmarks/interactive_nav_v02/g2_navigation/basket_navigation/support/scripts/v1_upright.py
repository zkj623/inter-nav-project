"""Search two-sided chair pushes on V1 with an upright G2 and measured
V0 hand posture. Off-marker simulated skill search, never an official score.
The geometry screen provides hypotheses. No inferences about collisions
in the unsimulated part of the robot trajectory are made here.
"""
from pathlib import Path
import os,sys,math,itertools
import numpy as np,cv2
from scipy import ndimage as ndi
from v1_release import R,ROOT,sha,read,emit,table
from v1_case_graph import setup,route
from v1_transport import Transfer
from v1_guard import view as problem
from v1_robustslide import layers,valid,bridge,interp
import planner,staging,refine_exit
from staging import view,dilated
from perception import rotation
from wrist_bound import GravityCompensation
def rot(a):
    return rotation(a)[:2,:2]
def mirror(q):
    # Compare both arm chains by link origins after a Cartesian reflection,
    # including the inner and outer pads. Fit signs only. Column ordering is
    # inferred by name. Candidate joint angles must be within URDF limits.
    g=GravityCompensation();k=g.k
    fk=k.fk(q,np.eye(4))
    fixed=np.diag([1.,-1.,1.])
    result=q.copy()
    for n in q:
        if 'body_joint' in n and n[-1] in '45':result[n]=-q[n]
    errors={}
    for s,p in ('lr','rl'):
        pl=[n for n in fk if n.startswith('arm_'+p+'_')or n.startswith('gripper_'+p+'_') and n.endswith(('_link1','_link4'))]
        def switch(n):return n.replace('_'+p+'_','_'+s+'_')
        def joint(n):return next(a for a in q if a[6:]==switch(n[6:]))
        src=sorted([n for n in q if 'arm_'+p in n])
        fit=[]
        for n in q:
            if 'gripper_'+p in n:result[joint(n)]=q[n]
        for signs in itertools.product((1.,-1.),repeat=7):
            x={joint(n):v*q[n]for n,v in zip(src,signs)}
            if any(k.by_name[n]['lower']-1e-6>v or v>k.by_name[n]['upper']+1.e-6 for n,v in x.items()):continue
            f=k.fk(dict(result,**x),np.eye(4))
            diff=[np.linalg.norm(f[switch(n)][:3,3]-fixed@fk[n][:3,3]) for n in pl]
            fit.append((max(diff),sum(diff),x))
        err,_,res=min(fit,key=lambda x:x[:2])
        result.update(res);errors[s]=err
    tq=g.torques(result,np.eye(4))
    print('MIRROR mm',[round(v*1.e3,4)for v in errors.values()],'Nm',round(max(abs(v) for n,v in tq.items() if 'body_joint' in n),2),flush=True)
    return result,errors
def safe_cells(mask,points):
    tags=cv2.connectedComponents(mask.astype(np.uint8),connectivity=4)[1]
    return [int(tags[p]) for p in points]
def capsule_mask(s,base,asset,heading,centre,yaw,extra=True):
    stow=view('case_handheld',heading,'standby')
    k=refine_exit.kernel_union(asset,yaw,stow)
    if extra:k=ndi.binary_dilation(k,np.ones((3,3),bool))
    return base&~planner.stamp(base.shape,k,s.cell(centre))
def load(sid):
    folder=R/('v1plan'+sid+'c')
    key=read(R/('v1pick'+sid+'c')/'choice.json')['tag']
    data,s,slots,h=problem(sid,folder,key)
    measures=read(folder/'fusion'/(key+'.json'))['measurements']
    j=next(i for i,o in enumerate(s.items)if o.asset=='chair_dining')
    chair=s.items[j];o=measures[chair.key]
    assert chair.key=='O02' and o['supported'] and o['seen']>=2 and not o['alternatives']
    tasks=[t for t in data['tasks'] if slots[t['id']]['selected']==[chair.key]]
    assert all(not slots[t['id']]['physical_execution_authorized']and slots[t['id']]['route'] for t in tasks)
    setup()
    eng=Transfer(sid,s,measures)
    occ,free=eng.context((),j)
    _,_,movable,base=layers(s,chair,eng,j)
    return s,chair,tasks,occ,free,movable,h,measures
def transform(skill,chair,sign,turn):
    home=np.array(chair.xy)
    # Rotate to the observation, reflect about local Y in the demonstration
    # frame (the demo's object frame is yaw 90).
    symmetry=np.diag([1.,1.]) if sign==1 else np.diag([-1.,1.])
    angle=(chair.yaw-90.+180)%360.-180
    p=skill['base_yaw_deg']
    heading=(angle+(p if sign>0 else 180.-p)+turn+180)%360.-180
    M=rot(angle+turn)@symmetry;d=rot(heading)[:,0]
    def transfer(k):return home+M@(np.asarray(skill[k])-skill['expected_center_m'])
    return heading,transfer('reference_xy_m'),transfer('approach_xy_m'),d
def search(dst,sid):
    src=R/'one_loop01/plan.json'
    demo=read(src)
    assert read(R/'one_review_loop01/summary.json')['passed'] and not demo['physical_execution_authorized']
    mirrored,errors=mirror(demo['proposal'])
    s,o,tasks,occ,free,whole,h,measures=load(sid)
    c=np.asarray(o.xy);old=s.cell(c)
    assert sid in ['S10','S05']
    rows=[];solutions=[]
    for sign,turn in itertools.product((1,-1),(0.,-5.,5.)):
        a,contact,approach,d=transform(demo,o,sign,turn)
        stow=view('case_handheld',a,'standby')
        wide=free&~dilated(occ,stow)
        initial=capsule_mask(s,wide,o.asset,a,c,o.yaw)
        starts=[s.cell(t['start_position_m'])for t in tasks]
        goals=[s.cell(t['goal_position_m'])for t in tasks]
        labels=cv2.connectedComponents(initial.astype('uint8'),connectivity=4)[1]
        preq=[]
        for x in [.0,.06,.12,.18,.24,.32,.42,.5,.62,.75]:
            for y in [0.,-.12,.12,-.21,.21,-.3,.3,-.39,.39,-.54,.54]:
                p=approach-d*x+np.array([-d[1],d[0]])*y
                if not labels[s.cell(p)] or not valid(initial,interp(s,p,(approach-p),1.)):continue
                preq.append((x,y,p))
        valid_push=[]
        for length in np.arange(3,61,1)*.03:
            if not valid(whole,interp(s,c,d,length)):break
            if not valid(wide,interp(s,approach,d,length+.10)):break
            valid_push.append(length)
        print('SIDE',sid,sign,turn,round(a,2),[bool(x[s.cell(v)]) for x,v in [(initial,approach),(free,approach),(wide,approach),(whole,c),(wide,contact)]],len(preq),round(max(valid_push or [0]),2),flush=True)
        # Build the post-release mask locally to test the full chair envelope.
        obj=refine_exit.kernel_union(o.asset,o.yaw,stow)
        obj=ndi.binary_dilation(obj,np.ones((3,3),bool))
        for j,t in enumerate(tasks):
            start=starts[j];goal=goals[j];seq=[]
            pre=[p for p in preq if labels[start] and labels[start]==labels[s.cell(p[2])]]
            for length in valid_push:
                xy=c+d*length
                after=wide&~planner.stamp(wide.shape,obj,s.cell(xy))
                if not after[start] or not after[goal] or not pre:continue
                tags=cv2.connectedComponents(after.astype(np.uint8),connectivity=4)[1]
                if not tags[start] or tags[start]!=tags[goal]:continue
                q=[p for p in pre if tags[s.cell(p[2])]==tags[start]]
                if not q:continue
                seq.append(float(length))
                for x,y,p in q:
                    solutions.append(dict(task=t['id'],sign=sign,turn=turn,heading=a,x=x,y=y,stand=p,shift=length,xy=xy,contact=contact,approach=approach))
            row=dict(task=t['id'],sign=sign,turn=turn,heading=a,before=int(labels[start]),goal=int(labels[goal]),start_ok=int(wide[start]),goal_ok=int(wide[goal]),stands=len(pre),max_shift_m=max(valid_push or [0]),usable=len(seq),first=min(seq) if seq else None,last=max(seq) if seq else None)
            rows.append(row)
            if seq:print('FOUND',t['id'],sign,turn,len(pre),round(min(seq),2),round(max(seq),2),flush=True)
    dst.mkdir()
    table(dst/'directions.csv',rows)
    emit(dst/'proposals.json',solutions)
    emit(dst/'summary.json',dict(scene=sid,solutions=len(solutions),tasks=list(sorted({z['task']for z in solutions})),mirror_errors_m=errors,proposal=mirrored,origin=sha(src),perception=h,code=sha(Path(__file__)),search=sha(dst/'proposals.json'),physical_execution_authorized=False))
if __name__=='__main__':search(Path(sys.argv[1]).resolve(),sys.argv[2])
