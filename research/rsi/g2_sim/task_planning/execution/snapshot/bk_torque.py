"""Kinematic necessary condition for preserving the released basket arm shape.
Only quasi-static gravity and vertical payload. Does not exclude fresh arm IK.
"""
import math,sys,os,hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from wrist_bound import GravityCompensation
from bk_source import C,B
from v1_release import ROOT,R,sha,read,emit,table
from bk_seedwide import joints,curve,sequences
def evaluate(dst):
    assert __debug__ and not dst.exists()and dst.parent==R
    g=GravityCompensation();k=g.k;names=['idx%02d_body_joint%d'%(i,i)for i in range(1,6)]
    urdf=R/'grasp_white01/generated/g2_crs_omnipicker.urdf'
    data=ET.parse(urdf).getroot()
    kids=defaultdict(list)
    for j in data.findall('joint'):kids[j.find('parent').get('link')].append(j.find('child').get('link'))
    def body_mass(name):
        value=data.find("link[@name='%s']/inertial/mass"%name)
        return float(value.get('value'))if value is not None else 0.
    def weight(name):return body_mass(name)+sum(weight(v)for v in kids[name])
    m3=weight('body_link3');m2=body_mass('body_link2')
    assert kids['body_link2']==['body_link3']
    t0=np.eye(4);t0[2,3]=.0404
    skill,standby,opn,pre,touch,closed,high=joints()
    fk0=k.fk(standby,t0);goal=k.fk(touch,t0)
    def mat(f,i):return f['body_link%d'%i]
    def point(f,i):return mat(f,i)[:3,3]
    # All three pitch axes are parallel in the level-base frame.
    for i,name in enumerate(names[:3],start=1):
        q=standby.copy();q[name]=.001
        a=Rotation.from_matrix(mat(k.fk(q,t0),i)[:3,:3]@mat(fk0,i)[:3,:3].T).as_rotvec()/.001
        assert abs(standby[name])<1.e-5 and np.allclose(a,[0.,1.,0.],atol=1.e-5)
        assert k.by_name[name]['effort']==50.
    l1=point(fk0,2)[2]-point(fk0,1)[2];l2=point(fk0,3)[2]-point(fk0,2)[2]
    assert np.allclose([l1,l2],[.36,.38],atol=1.e-5)
    p2=data.find("link[@name='body_link2']/inertial/origin")
    cog=np.r_[np.fromstring(p2.get('xyz'),sep=' '),1.]
    local=(mat(fk0,2)@cog)[:3]-point(fk0,2)
    assert np.linalg.norm(local[:2])<1.e-4
    gap=point(goal,3)[2]-point(goal,1)[2]
    assert np.allclose(point(goal,4),point(goal,3))
    # With the seed arms and full tool frame fixed, the rigid link5 pose
    # is fixed. The last torso rotation is about its vertical axis, so
    # link3 is also fixed with respect to that frame.
    for m in [goal,fk0,k.fk(pre,t0),k.fk(high[-1],t0)]:
        assert np.allclose(mat(m,5)[:3,:3].T@(point(m,5)-point(m,3)),[0.,0.,.149],atol=1.e-5)
    alpha_low=k.by_name[names[0]]['lower'];alpha_high=k.by_name[names[0]]['upper']
    assert -math.pi/2<=alpha_low<=alpha_high<=.0001
    lim=50.
    # Using g=9.80 for the lower bound and 9.81 for trace consistency.
    gravity_lo=9.80
    coeff=m2*local[2]+m3*l2
    bounds=[]
    for dz in (0.,.005,.010,.020,.030,.050,.10):
        lowest=max(-1.,(gap-dz-l1)/l2)
        highest=min(1.,(gap+dz-l1*math.cos(alpha_low))/l2)
        assert lowest<=highest
        sin_min=math.sqrt(max(0.,1.-max(abs(lowest),abs(highest))**2))
        for payload in (0.,1.):
            diff=gravity_lo*((coeff+l2*payload)*sin_min-m2*abs(local[0]))
            bounds.append(dict(height_tolerance_mm=dz*1000.,payload_kg=payload,cos_floor=lowest,cos_ceiling=highest,absolute_sine_min=sin_min,difference_lower_Nm=diff,peak_lower_Nm=diff/2.,torque_ceiling_Nm=lim,necessary_condition_violated=int(diff>2.*lim)))
    rows=[];events=[];co=np.array(skill['object_position'])[:2]
    model_errors=[];axis_errors=[]
    def step(stage,p,q):
        F=k.fk(q,t0);t=g.torques(q,t0);load=[t[n]for n in names[:3]]
        a,b=q[names[0]],q[names[0]]+q[names[1]]
        x2=point(F,2);x3=point(F,3)
        axis_errors.append(abs(x3[2]-point(F,1)[2]-l1*math.cos(a)-l2*math.cos(b)))
        expected=-9.81*(coeff*math.sin(b)+m2*local[0]*math.cos(b))
        actual=load[1]-load[2]
        model_errors.append(abs(expected-actual))
        held=[x-9.81*(co[0]-point(F,i+1)[0])for i,x in enumerate(load)]
        rows.append(dict(stage=stage,fraction=p,pitch1_rad=a,pitch12_rad=b,height_m=x3[2]-point(F,1)[2],joint1_Nm=load[0],joint2_Nm=load[1],joint3_Nm=load[2],peak_Nm=max(map(abs,load)),model_Nm=expected,measured_difference_Nm=actual,loaded_peak_Nm=max(map(abs,held))if stage in ('lift','close')else None))
    for name,keys,n in sequences(standby,opn,pre,touch,closed,high):
        path=curve(keys)
        for p in np.linspace(0.,1.,n):step(name,p,path(p))
    rng=np.random.default_rng(241624)
    for i in range(200):
        q=closed.copy()
        for name in names+[n for n in closed if 'arm_'in n]:
            j=k.by_name[name];q[name]=rng.uniform(j['lower'],j['upper'])
        step('posture_check',float(i),q)
    print('TORQUE',round(m3,5),round(gap,6),round(max(model_errors),5),round(max(axis_errors),6),'bound',round(bounds[0]['peak_lower_Nm'],4),flush=True)
    assert max(axis_errors)<1.e-5 and max(model_errors)<.35
    # Tiny inertial offsets and the gravity convention may differ. Reserve
    # 0.5 Nm on the difference for arithmetic and model consistency.
    for x in bounds:
        x['conservative_peak_Nm']=x['peak_lower_Nm']-.25
        x['necessary_condition_violated']=int(x['conservative_peak_Nm']>lim)
    assert all(x['necessary_condition_violated']for x in bounds if x['height_tolerance_mm']<=30.)
    for stage in ['unfold','lean','lower','close','lift','straight']:
        subset=[v for v in rows if v['stage']==stage]
        over=[q for q in subset if q['peak_Nm']>lim]
        loaded=[r['loaded_peak_Nm']for r in subset if r['loaded_peak_Nm']is not None]
        events.append(dict(stage=stage,steps=len(subset),exceeded=len(over),first=over[0]['fraction']if over else None,peak_Nm=max(q['peak_Nm']for q in subset),plus_payload_Nm=max(loaded)if loaded else None))
    dst.mkdir()
    table(dst/'trace.csv',rows);table(dst/'limits.csv',bounds);table(dst/'phases.csv',events)
    emit(dst/'summary.json',dict(seed=sha(B/'basket_test/grasp_seed.json'),urdf=sha(urdf),code=sha(Path(__file__)),gravity=sha(ROOT/'scripts/wrist_bound.py'),commit=C,coefficient_kg_m=coeff,body2_mass_kg=m2,body2_com_z_m=local[2],subtree3_kg=m3,seed_pitch_height_m=gap,joint1_low_rad=alpha_low,l1_m=l1,l2_m=l2,consistency_Nm=max(model_errors),geometry_m=max(axis_errors),random_samples=200,phases=events,lower=bounds,files={q.name:sha(q)for q in dst.iterdir()},physical_execution_authorized=False,scope='Only a necessary condition. Same released wrist frames, relative arm configuration, level base and unassisted quasi-static gravity. Height tolerance is for the difference of pitch pivots 3 and 1. No external support, inertial torques or side loads. Excludes the same folded seed even if base XY and pitch joints can change. Other arm IK, other grips, rolling, actuation changes or physical hardware are not covered.'))
if __name__=='__main__':evaluate(Path(sys.argv[1]).resolve())
