"""Sampled replay of ACT link and payload swept volumes on the previous seven maps.
This is only a geometric rejection step. No path or physical completion follows from it.
"""
import os,sys,math,json,hashlib
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from dataset import read,save,table,sha,L,TR,MODELS,TARGET
from bridge import rotation

PRE=Path(os.environ['PRE'])
PLAN=Path(os.environ['PLAN'])
sys.path.insert(0,str(PLAN/'cpu'))
import basket,bk_space,bk_core
sys.path.insert(0,str(TR))
from g2_kinematics import Kinematics
R=L/'results'
ROOT=PRE/'results/bcpt07'
B=ROOT/'cpu/inputs'
MESH=TR/'robot_assets'
URDF=TR/'generated/g2_crs_omnipicker.urdf'
LIMITS=read(B/'seed.json')['limits']
S=.015
MID=100

def hull(path):
    with np.load(path)as f:p=f['vertices'].astype(float)
    return p[ConvexHull(p).vertices]

def add(image,points):
    lo=points[:,2].min();hi=points[:,2].max()
    v=np.rint(points[:,:2]/S).astype('i4')+MID
    assert v.min()>0 and v.max()<2*MID
    shape=cv2.convexHull(v)
    for i,(bottom,top) in enumerate(LIMITS):
        if hi>=bottom and lo<=top:cv2.fillConvexPoly(image[i],shape,1)

def extract(out):
    model=Kinematics(URDF)
    links={p.stem:hull(p)for p in sorted(MESH.glob('*.npz')) if p.stem in model.links}
    assert len(links)==39
    obj=hull(B/'basket_woven.npz')
    assert sha(B/'basket_woven.npz')==sha(TR/'object_assets/basket_woven.npz')
    assert sha(URDF)==sha(PRE/'results/grasp_white01/generated/g2_crs_omnipicker.urdf')
    out.mkdir(exist_ok=True)
    for record in sorted((R/'pairs').glob('u??.json')):
        pair=read(record)
        folder=R/pair['center']
        assert sha(folder/'summary.json')==pair['center_sha']
        result=read(folder/'summary.json')
        file=folder/'trials'/result['trial']/'samples.json'
        target=out/(record.stem+'.npz')
        if target.exists():
            with np.load(target)as f:
                assert str(f['sha'])==sha(file) and str(f['code'])==sha(Path(__file__))
            continue
        raw=read(file);robot=np.zeros((4,2*MID+1,2*MID+1),'u1');payload=robot.copy()
        for sample in raw:
            assert math.dist(sample['base_position'],[0.,0.,.04])<1e-3
            T=np.eye(4);T[:3,3]=sample['base_position']
            trans=model.fk(sample['joint_positions'],T)
            for name,xyz in links.items():
                a=trans[name]
                add(robot,xyz@a[:3,:3].T+a[:3,3])
            rot=Rotation.from_quat(np.roll(sample['object_quaternion'],-1)).as_matrix()
            add(payload,obj@rot.T+sample['object_position'])
        np.savez_compressed(out/(record.stem+'_tmp.npz'),robot=robot,payload=payload,sha=sha(file),
               code=sha(Path(__file__)),n=len(raw),complete=result['complete_success'])
        (out/(record.stem+'_tmp.npz')).replace(target)
        print(record.stem,len(raw),int(robot.sum()),int(payload.sum()),flush=True)
def environment(sid):
    with np.load(B/sid/'static.npz')as d:f={k:d[k]for k in d.files}
    assert abs(float(f['resolution'])-.03)<1e-6
    req=read(B/sid/'request.json')
    obs=basket.track(read(B/sid/'tracks.json'),sid,f,bk_space.library())
    scene=bk_core.scene(req,obs,f,B/'basket_woven.npz')
    return bk_space.Survey(scene,f), f['origin']

def screen(traces,dest):
    basket.integrity(ROOT/'cpu')
    bk_space.configure_inputs(B)
    paths=sorted(traces.glob('u??.npz'));assert len(paths)==24
    total=None;points=0;full=0
    for f in paths:
        with np.load(f)as t:
            assert str(t['code'])==sha(Path(__file__))
            points+=int(t['n']);full+=bool(t['complete'])
            step=np.stack([t['robot'],t['payload']])
            total=step if total is None else np.maximum(total,step)
    occupied=[(np.argwhere(t>0)[:,::-1]-MID)*S for t in total.max(axis=0)]
    rows=[];cache={}
    for source in sorted((ROOT/'all/tasks').glob('S??-T??.json')):
        q=read(source);p=(q.get('pose_screen')or{}).get('proposal')
        if not p:continue
        sid=q['task'][:3]
        if sid not in cache:cache[sid]=environment(sid)
        env,origin=cache[sid]
        j=next(i for i,a in enumerate(env.s.items)if a.key==p['key'])
        mask,flat=env.context(j)
        distance=[distance_transform_edt(~layer)*.03 for layer in mask]
        b=read(R/'bridge01'/source.name)
        nominal=np.asarray(b['pick']['nominal_base_xy_m'])
        phi=math.radians(p['base_yaw_deg'])
        assert np.allclose(nominal,np.asarray(p['stand'])+rotation(phi)[:,0]*.14,atol=1e-5)
        cell=np.rint((nominal-origin)/.03).astype(int)[::-1]
        def measure(center,angle):
            margins=[]
            for xy,dist in zip(occupied,distance):
                pix=np.rint((xy@rotation(angle).T+center-origin)/.03).astype(int)
                if (pix<0).any()or(pix>=dist.shape[::-1]).any():margins.append(0.)
                else:margins.append(float(dist[pix[:,1],pix[:,0]].min()))
            return margins
        gaps=np.array(measure(nominal,phi))
        samples=[]
        for delta in (0,-3.,3.):
            for ux in (0,-1,1):
                for uy in (0,-1,1):
                    c=nominal+.03*np.array([ux,uy])
                    samples.append(bool(flat[tuple(cell+[uy,ux])]) and min(measure(c,phi+math.radians(delta)))>0.)
        row=dict(task=q['task'],track=p['key'],orientation=p['orientation'],x_m=nominal[0],y_m=nominal[1],
                 yaw_deg=p['base_yaw_deg'],flat=int(flat[tuple(cell)]),nominal=int(samples[0]),robust27=int(all(samples)),
                 n_ok=sum(samples),min_grid_distance_cm=round(gaps.min()*100,3),
                 overlap_bands='|'.join(str(i)for i,gap in enumerate(gaps) if gap==0),
                 axis_resolved=int(p['orientation']=='primary'),
                 review=int(p['orientation']=='primary'and all(samples)),physical_execution_authorized=False)
        rows.append(row)
    assert len(rows)==22
    dest.mkdir()
    table(dest/'review.csv',rows)
    save(dest/'summary.json',dict(tasks=22,traces=24,full_success=full,points=points,links=39,limits=LIMITS,
         area_grid_m=.03,template_grid_m=S,urdf=sha(URDF),code=sha(Path(__file__)),counts={k:sum(t[k]for t in rows) for k in
         ('flat','nominal','robust27','axis_resolved','review')},single_asset=True,
         note='10Hz sampled link and payload convex footprints, nominal plus 26 neighboring stance variants. Excludes target from map. No path or contact certification. 180deg reversed starts require separate checks.'))
    print('sweep',read(dest/'summary.json')['counts'],'samples',points)
if __name__=='__main__':
    traces=R/'sweep_cache'
    extract(traces)
    if len(sys.argv)>1:screen(traces,Path(sys.argv[1]))
