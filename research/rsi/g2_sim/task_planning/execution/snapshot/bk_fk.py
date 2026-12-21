"""Exact-triangle screen for near-field docking under the published seed.
Evaluate the base, arms and fingertip contacts separately before PhysX.
"""
from pathlib import Path
import os,sys,math,numpy as np
from collections import Counter
from v1_release import R,ROOT,MODEL,read,emit,table,sha
from bk_source import B,C
from bk_seed import joints,curve
from perception import rotation
import chair_mesh
from chair_mesh import fcl
def access(dst):
    assert dst.parent==R and __debug__ and not dst.exists()
    source=R/'bkseed01';demo=read(source/'summary.json')
    assert sha(source/'motion.json')==demo['files']['motion.json']
    s,rest,base,pre,touch,close,high=joints()
    mesh=MODEL/'object_assets/basket_woven.npz'
    assert sha(mesh)==read(R/'bkinput01/summary.json')['mesh']
    with np.load(mesh) as f:v=f['vertices'].astype('f8');tri=f['faces'].astype('i4')
    m=fcl.BVHModel();m.beginModel(len(v),len(tri));m.addSubModel(v,tri);m.endModel()
    model=chair_mesh.Review();model.go(rest)
    base_z=float(model.mesh['base_link'].T[2,3])
    assert abs(base_z-.04)<.001 or abs(base_z)<.001,base_z
    floor=base_z-.04
    print('floor mm',round(1000.*floor,3),flush=True)
    # Wheel links have no triangle geometry here. Reference the nominal base Z of 40 mm.
    assert -.045<floor<.012
    def test(q,phase,alpha,angle=90.,offset=(0.,0.),where=.002):
        model.go(q)
        t=np.asarray(s['object_position'])+[offset[0],offset[1],floor+where-.002]
        a=rotation(angle);xy=v@a.T+t
        lower=xy.min(0);upper=xy.max(0)
        loaded=fcl.CollisionObject(m,fcl.Transform(a,t))
        near=1.;link=None;hits=[];tips=[];fingers=set()
        req=fcl.CollisionRequest(num_max_contacts=1)
        for name,obj in model.mesh.items():
            if (obj.lo-.06>upper).any() or (obj.hi+.06<lower).any():continue
            finger='gripper_'in name and name.endswith('_link4')
            contact=fcl.collide(loaded,obj.fcl,req,fcl.CollisionResult())>0
            if contact:
                if finger:tips.append(name);fingers.add(name.split('_')[1])
                else:hits.append(name)
            if not finger:
                gap=0. if contact else fcl.distance(loaded,obj.fcl,fcl.DistanceRequest(),fcl.DistanceResult())
                if gap<near:near=gap;link=name
        return dict(phase=phase,fraction=alpha,angle=angle,offset_x=offset[0],offset_y=offset[1],height=where,other=len(hits),nonpad='|'.join(sorted(hits)),tips='|'.join(sorted(tips)),touching_hands=len(fingers),closest_link=link,min_nonpad_mm=1000*near if link else None)
    profile=[];steps=[];sides=[]
    for angle in (90.,270.):
        for phase,keys,n in [('unfold',[rest,base],33),('lean',[base,pre],45),('lower',[pre,touch],31),('close',[touch,close],18),('straight',[rest,pre],51)]:
            a=curve(keys);subset=[]
            for val in np.linspace(0.,1.,n):subset.append(test(a(val),phase,float(val),angle))
            m0=min(t['min_nonpad_mm']for t in subset if t['min_nonpad_mm']is not None)
            stat=dict(phase=phase,angle=angle,steps=n,other=sum(bool(t['other'])for t in subset),contact=sum(bool(t['tips'])for t in subset),both=sum(t['touching_hands']==2 for t in subset),min_other_mm=m0)
            print('FK',angle,phase,stat['other'],stat['contact'],stat['both'],round(m0,3),flush=True)
            steps.extend(subset);profile.append(stat)
        for x in [.0,.002,.005,-.002,-.005,.012,.02,.03,.06,.1,.18]:
            for dz in [.0,.002]:
                sides.extend([test(rest,'stow',0.,angle,(x,0.),dz),test(touch,'touch',1.,angle,(x,0.),dz),test(close,'close',1.,angle,(x,0.),dz)])
    dst.mkdir();table(dst/'phase.csv',profile);table(dst/'sweep.csv',steps);table(dst/'sensitivity.csv',sides)
    emit(dst/'summary.json',dict(commit=C,profile=profile,floor_m=floor,mesh=sha(mesh),seed=sha(source/'motion.json'),code=sha(Path(__file__)),outputs={f.name:sha(f)for f in dst.iterdir()},physical_execution_authorized=False,scope='39 link meshes, excluding wheel geometry. Sampled URDF meshes against the uncompressed basket triangle mesh, before lifting. The fingertip meshes may deliberately intersect when fully closed on the handle. No collision safety guarantee, no force prediction, no material compliance.'))
if __name__=='__main__':access(Path(sys.argv[1]).resolve())
