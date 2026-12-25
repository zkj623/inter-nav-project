"""Reconstruct basket-side distances for each sampled left outer-finger contact witness.
Do not change the official bilateral mesh threshold or label incompletely loaded fingers as passes.
"""
from vcommon import *
import trimesh,time
from collections import defaultdict
def audit(folder,mesh):
    z=read(folder/'summary.json')
    trial=folder/'trials'/z['trial']
    shots=read(trial/'samples.json')
    d=read(trial/'result.json')
    bound=1000*d['max_contact_point_surface_error_m']
    assert abs(bound-2.5)<1.e-8
    points=[];index=[];fdata=[]
    for i,a in enumerate(shots):
        forces=[sum(float(v)for k,v in a['finger_forces'].items() if k.startswith('gripper_'+s+'_')) for s in ('l_inner','l_outer','r_inner','r_outer')]
        fdata.append(forces)
        for w in a.get('contact_witnesses',[]):
            assert len(w['points_object'])==len(w['normal_force_n'])
            if w['link'].startswith('gripper_l_outer_'):
                points.extend(w['points_object']);index.extend([i]*len(w['points_object']))
    n=len(shots);fdata=np.array(fdata);f=fdata[:,1]
    times=np.array([a['t']for a in shots])
    hold=np.array([a['phase']=='hold'for a in shots])
    b=np.full(n,-1.,dtype=float)
    if points:
        pts=1000.*np.asarray(points)
        for i in range(0,len(pts),512):
            _,dist,_=trimesh.proximity.closest_point(mesh,pts[i:i+512])
            np.maximum.at(b,index[i:i+len(dist)],dist)
        assert np.isfinite(b).all()
    max_mesh=1000.*d['max_contact_surface_error_m']
    assert max(b)<=max_mesh+1e-4,(folder.name,max(b),max_mesh)
    incidents=[q for q in d.get('surface_error_events',[])if q['link'].startswith('gripper_l_outer_')]
    if any(b>bound+1e-5):assert incidents
    if incidents:
        peak=max(max(e['object_error_m'])for e in incidents)*1000.
        assert b.max()>=peak-1.e-4
    occupied=b>=0
    started=f>=.5
    samples=int(occupied.sum())
    signal=[dict(job=folder.name,t_s=round(times[i],5),outer_N=round(float(f[i]),6),
             inner_N=round(float(fdata[i,0]),6),right_outer_N=round(float(fdata[i,3]),6),
             left_outer_basket_mm=round(float(b[i]),6)if occupied[i]else'',decision_distance_mm=round(shots[i]['max_contact_surface_error_m']*1000,6),
             four=int(min(fdata[i])>=.5),lift_mm=round(shots[i]['lift_m']*1000,3))for i in range(n)]
    m=lambda a:float(a.max())if len(a)else None
    summary=dict(job=folder.name,method=z['vision_mode'].rsplit('_',1)[0],direction=z['vision_mode'][-1],
       task=z['episode']['pose_group'],source=sha(trial/'result.json'),strict=int(read(folder/'audit.json')['strict']),
       outer_load_samples=int(started.sum()),sampled_witness_frames=samples,left_outer_points=len(points),
       left_outer_start_s=float(times[started][0])if np.any(started)else None,left_outer_peak_N=float(max(f)),
       left_outer_hold_fraction=float(started[hold].mean()) if hold.any()else None,
       measured_max_basket_mm=m(b[occupied]),p95_basket_mm=float(np.quantile(b[occupied],.95))if samples else None,
       global_max_surface_mm=max_mesh,trigger_left_outer=int(bool(incidents)),
       trigger_time=incidents[0]['t']if incidents else None,
       source_object_peak_mm=1000*max(max(e['object_error_m'])for e in incidents)if incidents else None,
       source_finger_peak_mm=1000*max(max(e['finger_error_m'])for e in incidents)if incidents else None)
    return summary,signal
def run():
    path=V/'eval/outer';path.mkdir(exist_ok=True)
    m=np.load(TR/'object_assets/basket_woven.npz')
    mesh=trimesh.Trimesh(m['vertices'],m['faces'],process=False);mesh.apply_scale(1000.)
    for p in sorted((V/'runs').glob('*/audit.json')):
        f=path/(p.parent.name+'.json');a=f.with_suffix('.csv')
        if f.is_file():continue
        t=time.time()
        s,b=audit(p.parent,mesh)
        if not a.exists():table(a,b)
        save(f,s)
        print(s['job'],'sampled frames',s['sampled_witness_frames'],'left_outer max',s['measured_max_basket_mm'],'event',s['trigger_left_outer'],'sec',round(time.time()-t,2),flush=True)
if __name__=='__main__':run()
