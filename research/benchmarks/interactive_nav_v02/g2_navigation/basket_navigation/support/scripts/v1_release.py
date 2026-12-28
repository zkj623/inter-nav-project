"""Prepare an isolated V1 adapter. Assign no robot action or sensor credit.
Verify the actual release and keep labels outside the public input tree.
"""
from pathlib import Path
import sys,os,json,hashlib,csv,itertools,math
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
ROOT=Path(os.environ['ROOT']);R=ROOT/'results'
V=Path('/data20t/embodied/zkj/grscenes-benchmark-multiobject-s120-genie2-free-release-20261220')
OLD=Path(os.environ['SCENES'])
MODEL=Path(os.environ['G2_MODEL_ROOT'])
BENCH=Path(os.environ['BENCH'])
def read(f):return json.loads(f.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def emit(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    assert not p.exists()
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda z:z.tolist()))
def table(p,v):
    assert not p.exists()
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
def validate(d):
    assert d.parent==R and __debug__ and ROOT.stat().st_dev==os.stat('/tmp').st_dev!=os.stat('/').st_dev
    d.mkdir()
    snap=ROOT/'env/snapshot_v1.json'
    rev=read(snap)
    assert rev['branches']['grscenes-interaction-benchmark-v1']==rev['comparison']['head']
    assert rev['branches']['grscenes-interaction-benchmark-v0']==rev['comparison']['base']
    assert len(rev['branches'])==12
    fin=read(V/'FINAL_VALIDATION.json');proto=read(V/'protocol.json')
    assert not proto['robot_navigation_manipulation_validated']
    assert (fin['scene_count'],fin['task_count'],fin['environment_scale'],fin['robot_geometry_scale'],fin['object_geometry_scale'])==(10,100,1.2,1.,1.)
    assert proto['resolution_m']==.03
    sealed=read(V/'runtime_files_sha256.json')
    files=[]
    for name,key in sorted(sealed.items()):
        f=V/name
        assert f.is_file() and f.resolve().is_relative_to(V.resolve()),name
        actual=sha(f)
        files.append(dict(relative=name,size=f.stat().st_size,original=key,actual=actual,matches=bool(actual==key)))
    table(d/'files.csv',files)
    missing=[f['relative'] for f in files if not f['matches']]
    emit(d/'integrity.json',dict(entries=len(files),matched=len(files)-len(missing),different=missing,sha256={name:sha(V/name) for name in ['FINAL_VALIDATION.json','manifest.json','protocol.json','runtime_files_sha256.json','object_catalog.json']},physical_rollout_claim=proto['robot_navigation_manipulation_validated'],source=sha(snap)))
    print('RELEASE FILES',len(files),len(missing),missing[:8],flush=True)
    tasks=[];objects=[];layouts=[];keys=[];masses=[]
    for i in range(1,11):
        sid='S%02d'%i
        src=V/sid;prev=OLD/sid
        data=read(src/'episodes.json');reference=read(prev/'episodes.json')
        oldtasks={t['id']:t for t in reference['tasks']}
        olditems={q['instance_id']:q for q in reference['objects']}
        with np.load(src/'evaluation_grid.npz') as z,np.load(prev/'evaluation_grid.npz') as old:
            assert abs(float(z['resolution'])-.03)<1.e-8 and abs(float(old['resolution'])-.025)<1.e-8
            o=z['origin'].astype(float);b=old['origin'].astype(float)
            public={k:z[k] for k in ('nominal','optimistic','origin','resolution','blocked','base_blocked','floor')}
            layouts.append(dict(scene=sid,shape=list(z['nominal'].shape),old_shape=list(old['nominal'].shape),old_free_m2=float(old['nominal'].sum()*.025**2),new_free_m2=float(z['nominal'].sum()*.03**2),grid=sha(src/'evaluation_grid.npz'),episode_hash=sha(src/'episodes.json'),old_scene=sha(prev/'episodes.json')))
        roster=[];jobs=[]
        for item in data['objects']:
            key=item['instance_id'];old=olditems[key]
            my=np.asarray(item['position_m']);ex=np.asarray(old['position_m'])
            moved=math.dist(my[:2],ex[:2]*1.2)
            turn=abs((item['yaw_deg']-old['yaw_deg']+180)%360-180)
            size=bool(np.allclose(item['dimensions_m'],old['dimensions_m'],atol=1.e-6,rtol=0))
            same=all(item[k]==old[k] for k in ('asset_id','mass_kg','static_friction','dynamic_friction'))
            park=math.dist(item['parking_position_m'][:2],np.asarray(old['parking_position_m'][:2])*1.2)
            objects.append(dict(scene=sid,key=key,asset=item['asset_id'],mass_kg=item['mass_kg'],identity_and_dynamics_equal=int(same),size_equal=int(size),offset_from_scaled_xy_m=moved,z_delta_mm=1000*(my[2]-ex[2]),yaw_delta_deg=turn,parking_from_scaled_m=park))
            roster.append(dict(key=key,asset=item['asset_id'],park=item['parking_position_m'][:2]))
            masses.append(item['mass_kg'])
        assert len(roster)==3 and len(set(o['asset'] for o in roster))==3
        for t in data['tasks']:
            key=t['id'];old=oldtasks[key]
            u,v=[np.array(t[k])[:2] for k in ('start_position_m','goal_position_m')]
            a,before=[np.array(old[k])[:2] for k in ('start_position_m','goal_position_m')]
            assert all(math.dist(y,o+.03*np.asarray(t[k][::-1]))<1.e-4 for y,k in [(u,'start_cell'),(v,'goal_cell')])
            ang=abs((math.degrees(t['start_yaw_rad']-old['start_yaw_rad'])+180)%360-180)
            tasks.append(dict(scene=sid,task=key,start_from_scaled_m=math.dist(u,a*1.2),goal_from_scaled_m=math.dist(v,before*1.2),yaw_change_deg=ang,class_changed=int(old['class']!=t['class']),old_length_m=old['cleared_route_length_m'],new_length_m=t['cleared_route_length_m'],goal_tolerance_m=t['goal_tolerance_m']))
            assert t['goal_tolerance_m']==.5
            jobs.append({k:t[k] for k in ['id','start_position_m','goal_position_m','start_yaw_rad','goal_tolerance_m']})
        assert len(jobs)==10
        path=d/'inputs'/sid
        emit(path.with_suffix('.json'),dict(scene=sid,tasks=jobs,inventory=roster,frame='world metres, Z up',pitch_m=.03,version='GRScenes-v1',scope='Known structure, catalogue and declared parking. Excludes object poses, task class, reference route and scoring grids.'))
        np.savez_compressed(path.with_suffix('.npz'),**public)
        keys.append(dict(scene=sid,grid=sha(path.with_suffix('.npz')),tasks=sha(path.with_suffix('.json'))))
        print('INPUTS',sid,flush=True)
    for name,v in [('changes',tasks),('objects',objects),('maps',layouts),('input_hashes',keys)]:table(d/(name+'.csv'),v)
    q=dict(snapshot=sha(snap),integrity=sha(d/'integrity.json'),runtime=str(V),manifest=sha(V/'manifest.json'),source=rev['comparison']['head'],inputs=sha(d/'input_hashes.csv'),old_grid_m=.025,new_grid_m=.03,same_geometry=sum(t['size_equal'] for t in objects),same_identity_and_dynamics=sum(t['identity_and_dynamics_equal'] for t in objects),mass_range=[min(masses),max(masses)],rotation_changed=sum(v['yaw_delta_deg']>.01 for v in objects),moved_over_cell=sum(v['offset_from_scaled_xy_m']>.03 for v in objects),park_moved=sum(v['parking_from_scaled_m']>.03 for v in objects),start_changed=sum(t['start_from_scaled_m']>.03 for t in tasks),goal_changed=sum(t['goal_from_scaled_m']>.03 for t in tasks),pair_changed=sum(max(t['start_from_scaled_m'],t['goal_from_scaled_m'])>.03 for t in tasks),yaw_changed=sum(t['yaw_change_deg']>1. for t in tasks),role_changed=sum(t['class_changed'] for t in tasks),scope='Differences are from the actual v0 runtime used in this project after multiplying XY by 1.2 about the world origin. This is not a comparison to an intermediate 1.20x release. Changes count deviations larger than one V1 cell. This checks inputs, not robot success.',physical_execution_authorized=False)
    emit(d/'summary.json',q)
    print('PREPARED',q['same_geometry'],q['same_identity_and_dynamics'],q['pair_changed'],q['moved_over_cell'],flush=True)
if __name__=='__main__':validate(Path(sys.argv[1]).resolve())
