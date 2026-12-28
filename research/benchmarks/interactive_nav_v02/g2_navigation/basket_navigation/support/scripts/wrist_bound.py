"""Necessary reach test under the upstream *upright* review envelope.
This establishes a bound only for the archived pairs of wrist frames.
Horizontal base motion and changing the elbow angles cannot alter it.
"""
import os,sys,json,math
from pathlib import Path
import numpy as np
from pose_eval import write_csv
ROOT=Path(os.environ['ROOT']); P=ROOT/'results'
sys.path.insert(0,str(P/'grasp_white01'))
from fast_gravity_compensation import GravityCompensation
from upright_constraints import MAX_TORSO_TILT_DEG,MAX_BODY_JOINT_DEG,MAX_STATIC_EFFORT_FRACTION
def read(p):return json.loads(p.read_text())
def formula(g):
    k=g.k;b=[k.by_name[f'idx0{i}_body_joint{i}'] for i in range(1,6)]
    assert all(np.allclose(j['axis'],[0,1,0]) and np.allclose(j['origin'][:3,:3],np.eye(3)) for j in b[:3])
    assert b[0]['upper']<=.0001 and b[1]['lower']>=-.0001
    assert MAX_BODY_JOINT_DEG<=45. and MAX_TORSO_TILT_DEG<=45.
    start_height=b[0]['origin'][2,3]
    links=[j['origin'][2,3] for j in b[1:3]]
    up=b[4]['origin'][2,3]+k.by_name['idx20_arm_base_joint']['origin'][2,3]
    assert all(np.allclose(j['origin'][:2,3],0) for j in [*b[1:],k.by_name['idx20_arm_base_joint']])
    # Shoulder is the center of the second joint of each arm. Both are symmetric.
    for prefix,side,sign in [('2','l',1),('6','r',-1)]:
        joints=[k.by_name[f'idx{prefix}{i}_arm_{side}_joint{i}'] for i in range(1,8)]
        rr=[j['origin'][:3,3] for j in joints]
        assert np.allclose(joints[0]['axis'],[0,0,1])
        assert np.allclose(rr[0],[0,0,sign*.069]) and np.allclose(rr[1],[0,0,.1745])
        assert np.allclose(joints[0]['origin'][:3,2],[0,0,sign],atol=1e-6)
        assert np.allclose(rr[2],0) and np.allclose(rr[6],0)
        assert np.allclose(joints[4]['axis'],[0,0,1]) and np.allclose(rr[5][:2],0)
        span=np.linalg.norm(rr[3])+np.linalg.norm(rr[4]+joints[4]['origin'][:3,:3]@rr[5])
        assert .601<span<.603
    # Torque differences of consecutive collinear pitch axes under vertical gravity.
    # No speed, acceleration, object load or contact force is assumed.
    gain=[]
    for i in (0,1):
        mass,com=g.e.inertia[b[i]['child']]
        assert np.allclose(com[:2],0)
        assert [j['child'] for j in k.joints if j['parent']==b[i]['child']]==[b[i+1]['child']]
        assert g.js[i+1]['name']==b[i+1]['name']
        gain.append(9.81*(mass*com[2]+g.groupmass[i+1]*links[i]))
    bounds={}
    for label,fraction in [('geometry_only',None),('urdf',1.),('upright',MAX_STATIC_EFFORT_FRACTION)]:
        rad=math.radians(MAX_BODY_JOINT_DEG)+.00011
        angles=[rad,rad]
        if fraction is not None:
            for i in (0,1):
                cap=fraction*(b[i]['effort']+b[i+1]['effort'])
                angles[i]=min(rad,math.asin(min(1.,cap/gain[i])))
        hinge=start_height+sum(d*math.cos(r) for d,r in zip(links,angles))
        shoulder=hinge+up*math.cos(math.radians(MAX_TORSO_TILT_DEG))
        # 0.1 mm allowance for decimal rounding in exported URDF.
        bounds[label]=dict(fraction=fraction,max_abs_q1_deg=math.degrees(angles[0]),max_abs_q1_plus_q2_deg=math.degrees(angles[1]),min_hinge_z_m=hinge,min_mean_shoulder_z_m=shoulder,min_mean_wrist_z_m=shoulder-span-.0001)
    return dict(bounds=bounds,link_lengths=links,z0=start_height,upper_axis_offset_m=up,arm_max_span_m=span,max_tilt_deg=MAX_TORSO_TILT_DEG,max_abs_body_joint_deg=MAX_BODY_JOINT_DEG,torque_difference_factor_nm=gain)
def check(g,a,q):
    pose=g.k.fk(q)
    s=np.mean([pose['arm_'+side+'_link2'][:3,3] for side in ('l','r')],axis=0)
    w=np.mean([pose['arm_'+side+'_link6'][:3,3] for side in ('l','r')],axis=0)
    q1=q.get('idx01_body_joint1',0.);q2=q.get('idx02_body_joint2',0.)
    h=a['z0']+np.dot(a['link_lengths'],np.cos([q1,q1+q2]))+a['upper_axis_offset_m']*pose['body_link5'][2,2]
    assert abs(h-s[2])<1e-5
    assert max(np.linalg.norm(pose['arm_'+b+'_link6'][:3,3]-pose['arm_'+b+'_link2'][:3,3]) for b in ('l','r'))<=a['arm_max_span_m']+1e-6
    tau=np.array(list(g.torques(q).values()))[:3]
    e=np.diff(tau)-np.array(a['torque_difference_factor_nm'])*np.sin([q1,q1+q2])
    assert np.max(np.abs(e))<1e-5,e
    return w[2],s[2],max(abs(e))
def main(out):
    out.mkdir()
    g=GravityCompensation()
    a=formula(g)
    checks=[];rng=np.random.default_rng(5121)
    for _ in range(512):
        q={j['name']:float(rng.uniform(j['lower'],j['upper'])) for j in g.js}
        checks.append(check(g,a,q)[2])
    a['random_checks']=dict(n=len(checks),max_torque_identity_residual_nm=max(checks))
    library=read(P/'sweeps01/library.json')['assets']
    rows=[];by={}
    for name,m in library.items():
        data=read(Path(m['sample_path']))
        choice=[]
        for kind in ['close','contact_refine','lift','hold']:
            samples=[r for r in data if r['phase']==kind]
            if not samples:continue
            r=samples[-1] if kind!='lift' else samples[0]
            w,s,e=check(g,a,r['joint_positions'])
            z=r['base_position'][2]
            record=dict(asset=name,phase=kind,time=r['t'],recorded_mean_wrist_m=w,recorded_mean_shoulder_m=s,base_height_m=z,wrist_above_floor_m=w+z,**{key+'_shortfall_mm':1000*(v['min_mean_wrist_z_m']-w) for key,v in a['bounds'].items()})
            rows.append(record);choice.append(record)
        key=next(r for r in choice if r['phase']=='lift')
        by[name]=dict(phase=key['phase'],mean_wrist_z_m=key['recorded_mean_wrist_m'],min_mean_z_geometry_m=a['bounds']['geometry_only']['min_mean_wrist_z_m'],geometry_shortfall_mm=key['geometry_only_shortfall_mm'],upright_shortfall_mm=key['upright_shortfall_mm'],above_geometric_floor=key['geometry_only_shortfall_mm']<=0.,status='reject_same_wrist_pair' if key['geometry_only_shortfall_mm']>0 else 'IK_not_established')
    a.update(assets=by,geometry_rejections=sum(not q['above_geometric_floor'] for q in by.values()),upright_rejections=sum(q['upright_shortfall_mm']>0 for q in by.values()),scope='Necessary condition only. Base level. Same pair of wrist frames relative to the asset at lift start, fixed base height. Arm link6/7 joint origins, not the finger tips. Upstream upright review envelope, not hardware. The first bound uses no loads or torque model. The other bounds assume robot-link gravity only in a static posture. A changed wrist pose or a different contact strategy requires a new test.')
    write_csv(out/'wrist_height.csv',rows)
    (out/'summary.json').write_text(json.dumps(a,indent=2,default=lambda v:v.item()))
    print(a['bounds'],a['geometry_rejections'],a['upright_rejections'],a['assets']['stool_wood_four_leg'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
