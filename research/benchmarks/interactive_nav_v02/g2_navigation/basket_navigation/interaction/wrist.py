"""Local, two-view wrist servo. No simulator object state."""
import os,sys,math,copy
from pathlib import Path
import numpy as np
sys.path.append(str(Path(os.environ['ROOT'])/'agents/approach'))
from skew import K,B,arm_ik,armnames,Rz

def retarget(original,plan,scan,base,yaw):
    # Narrow wrist null spaces: progressively reduce only the optional handle slide.
    errors=[]
    for slide in (.014,.010,.006,.0):
        try:
            q,info=_solve(original,plan,scan,base,yaw,slide)
            info.update(requested_slide=slide,discarded=errors)
            return q,info
        except ValueError as exc:errors.append(str(exc))
    raise ValueError(errors)

def _solve(original,plan,scan,base,yaw,slide):
    assert scan['accepted'] and scan['checks']['two_views']
    q=copy.deepcopy(original)
    a=scan['estimate']
    # Object frame in the nominal and measured robot frames. Resolve 180° symmetry only.
    nominal=math.radians(plan['base_yaw_deg'])
    center=Rz(-math.degrees(nominal))[:2,:2]@np.subtract(plan['expected_xy'],plan['pick'])
    sensed=Rz(-math.degrees(yaw))[:2,:2]@np.subtract(a['xy'],base[:2])
    delta=(a['yaw']-plan['object_yaw_deg']-math.degrees(yaw-nominal)+90.)%180.-90.
    if np.linalg.norm(sensed-center)>.014 or abs(delta)>3.:raise ValueError('outside local correction bounds')
    # Meter-scale vision noise and viewpoint bias are damped using the global fit.
    weight=.15*np.clip(1.-scan['spread_mm']/15.,.15,.85)
    measured=weight*np.asarray(a['xy'])+(1.-weight)*np.asarray(plan['expected_xy'])
    dest=Rz(-math.degrees(yaw))[:2,:2]@(measured-base[:2])
    angle=(a['yaw']-plan['object_yaw_deg']+90.)%180.-90.
    twist=float(np.clip(weight*angle-math.degrees(math.remainder(yaw-nominal,2*math.pi)),-1.,1.))
    R=Rz(twist)
    # The off-centre handle anchor on the negative-X end is close to
    # a transverse ridge. Slide along the handle toward its centre.
    direction=plan['object_yaw_deg']-plan['base_yaw_deg']
    axis=Rz(direction)[:2,0]
    tangent=Rz(direction)[:2,1]
    from skew import O,OBJ
    demo=K.fk(O['touch'],B)
    neutral=K.fk(original['touch'],B)
    slides={}
    for side in 'lr':
        link='arm_'+side+'_link7'
        v=neutral[link][:2,3]-center
        if v@axis>0:slides[side]=0.;continue
        sign=-1. if side=='r' else 1.
        reference=sign*(demo[link][0,3]-OBJ[0])
        existing=v@tangent-reference
        slides[side]=float(np.clip(-slide-existing,-.018,.018))
    if abs(tangent[0])>.95 and sum(slides.values())*tangent[0]<-.003:
        for side in 'lr':
            if abs(slides[side])<.0001:
                slides[side]=float(np.clip(-.70*sum(slides.values()),-.010,.010))
    shifts={}; peak=0.; worst=0.; angle_error=0.
    last={'l':None,'r':None}
    for i,state in enumerate([q['pre'],q['touch'],*q['lift']]):
        ref=state.copy();fk=K.fk(ref,B)
        for side in 'lr':
            target=fk['arm_'+side+'_link7'].copy()
            start=target[:3,3].copy()
            d=dest-center+(R[:2,:2]-np.eye(2))@(start[:2]-center)
            if np.linalg.norm(d)>.008:raise ValueError('wrist correction exceeds local trust region')
            d+=slides[side]*tangent
            target[:2,3]+=d
            target[:3,:3]=R@target[:3,:3]
            sol,pe,re=arm_ik(ref,state,target,side,last[side])
            err=np.max(np.abs(sol-[ref[k]for k in armnames[side]]))
            if not np.isfinite(pe+re+err) or pe>.20 or re>.10 or err>.125:raise ValueError('wrist IK rejected')
            if i>1 and np.max(np.abs(sol-last[side]))>.27:raise ValueError('wrist discontinuity')
            last[side]=sol
            worst=max(worst,float(pe));angle_error=max(angle_error,float(re));peak=max(peak,float(err))
            if i==1:shifts[side]=(d*1000).tolist()
    q['close'].update({k:v for k,v in q['touch'].items() if 'arm_' in k})
    return q,dict(slide_m=slides,delta_mm=shifts,twist_deg=twist,weight=float(weight),max_ik_mm=worst,max_ik_deg=angle_error,max_change_rad=peak,heading_deg=plan['base_yaw_deg'],nominal_center=center.tolist(),observed_center=sensed.tolist(),physical_execution_authorized=False)

def suspended(paths,plan):
    """Dual depth fit during carry. Solve rotation and translation jointly:
    roll or pitch moves the bottom of the load by more than the handle."""
    from bk_local2 import surface
    from perception import single_frame,rotation
    from scipy.spatial.transform import Rotation as Rot
    (tree,points,normals),extent=surface(plan['asset'])
    anchor=np.r_[plan['landing'],.199];R0=rotation(plan['object_yaw_deg'])
    def solve(f):
        v,_=single_frame(f)
        local=(v-anchor)@R0
        v=v[(np.abs(local[:,:2])<extent[:2]+.073).all(1)&(local[:,2]>-.046)&(local[:,2]<extent[2]+.044)]
        if len(v)<200:return
        v=v[::max(1,len(v)//1600)]
        R=R0.copy();t=anchor.copy()
        for i in range(28):
            x=(v-t)@R
            dist,k=tree.query(x)
            m=dist<max(.014,.048-i*.002)
            if m.sum()<len(v)*.54:return
            normal=normals[k[m]]@R.T
            src=points[k[m]]@R.T
            A=np.column_stack([normal,np.cross(src,normal)])
            b=((v[m]-src-t)*normal).sum(1)
            w=np.sqrt(np.minimum(1.,.004/(np.abs(b)+1e-8)))
            u=np.linalg.lstsq(A*w[:,None],w*b,rcond=1.e-7)[0]
            R=Rot.from_rotvec(u[3:]).as_matrix()@R
            t+=u[:3]
            if np.linalg.norm(u)<.00005:break
        d=tree.query((v-t)@R)[0]
        if np.median(d)>.007 or (d<.014).mean()<.68:return
        if np.linalg.norm(t-anchor)>.075 or R[2,2]<.96:return
        return t
    fits=[solve(f) for f in paths]
    if any(x is None for x in fits) or np.linalg.norm(fits[1]-fits[0])>.012:
        return dict(accepted=False,reach=0.)
    center=np.mean(fits,axis=0)
    delta=Rz(-plan['base_yaw_deg'])@(center-anchor)
    reach=0. if delta[0]>-.006 else float(min(.031,.005-.9*delta[0]))
    return dict(accepted=True,reach=reach,offset=delta.tolist(),views=[x.tolist() for x in fits])

def extend_motion(q,distance):
    """Keep the hands rigid relative to each other while increasing clearance."""
    for factor in (1.,.72,.48,.28):
        out=copy.deepcopy(q)
        try:
            for state in [out['pre'],out['touch'],*out['lift']]:
                ref=state.copy();fk=K.fk(ref,B)
                for side in 'lr':
                    target=fk['arm_'+side+'_link7'].copy()
                    target[0,3]+=distance*factor
                    sol,pe,re=arm_ik(ref,state,target,side)
                    err=max(abs(sol-[ref[k] for k in armnames[side]]))
                    if not np.isfinite(pe+re+err) or pe>.20 or re>.10 or err>.14:raise ValueError
            out['close'].update({k:v for k,v in out['touch'].items() if 'arm_' in k})
            return out,distance*factor
        except ValueError:pass
    return q,0.
