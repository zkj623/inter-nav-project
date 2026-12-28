"""Kinematic and quasi-static preflight of GitHub basket seed.
No episode annotations or state from a trial. Geometry screens precede simulation.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,sys,json,math,itertools
import numpy as np
from scipy.interpolate import PchipInterpolator
from bk_source import C,B
from v1_release import ROOT,R,read,sha,emit,table
from wrist_bound import GravityCompensation
import chair_mesh
from v1_s10_shape import outline
def joints():
    s=read(B/'basket_test/grasp_seed.json')['plan']
    rest=read(R/'runtime_chair10_01/pose.json')
    assert s['asset']=='basket_woven' and s['mode']=='bimanual_top' and s['object_yaw_deg']==90.
    assert len(s['q_lift'])==8 and s['hold_gripper_q']==0.
    def extend(q):
        x=rest.copy();x.update(q);return x
    base=extend(s['q_start']);pre=extend(s['q_pre']);touch=extend(s['q_grasp'])
    close=extend(s['q_close']);high=[extend(q)for q in s['q_lift']]
    assert set(rest)==set(pre)==set(base)==set(touch)==set(close)==set(high[-1])
    assert all('body_'in n or abs(pre[n]-base[n])<1.e-4 for n in base)
    return s,rest,base,pre,touch,close,high
def interp(a,b,x):return {k:(1.-x)*v+x*b[k]for k,v in a.items()}
def curve(keys):
    names=list(keys[0])
    x=PchipInterpolator(np.arange(len(keys)),np.array([[t[k]for k in names]for t in keys]),axis=0)
    return lambda f:dict(zip(names,x(f*(len(keys)-1))))
def sequences(rest,base,pre,touch,close,high):
    return [('unfold',[rest,base],81),('lean',[base,pre],81),('lower',[pre,touch],31),('close',[touch,close],15),('lift',[close,*high],81),('straight',[rest,pre],81)]
def run(dst):
    assert dst.parent==R and not dst.exists() and __debug__
    profile=read(R/'bkinput01/summary.json')
    assert sha(B/'basket_test/grasp_seed.json')==profile['seed']
    s,rest,base,pre,touch,close,high=joints()
    model=chair_mesh.Review();gravity=GravityCompensation()
    gj=[n for n in gravity.k.by_name if 'body_joint'in n]
    assert len(gj)==5
    limits=[gravity.k.by_name[n]['effort']for n in gj]
    assert np.allclose(limits,50.)
    height=read(R/'sweeps01/library.json')['limits']
    paths=[];summary=[];images={};collisions=Counter()
    for step,keys,n in sequences(rest,base,pre,touch,close,high):
        interpolate=curve(keys);seq=[]
        for j,f in enumerate(np.linspace(0.,1.,n)):
            q=interpolate(f);model.go(q)
            links={k:m.vertices()for k,m in model.mesh.items()}
            hits=model.self_hits()
            collisions.update(map(str,hits))
            tau=gravity.torques(q,np.eye(4))
            maxload=max(abs(tau[x])for x in gj)
            arm_load=max(abs(tau[x])/gravity.k.by_name[x]['effort']for x in tau if 'arm_'in x and gravity.k.by_name[x]['effort']>0.)
            active=[x for x in q if 'body_'in x or 'arm_'in x]
            excess=max(max(q[k]-gravity.k.by_name[k]['upper'],gravity.k.by_name[k]['lower']-q[k]) for k in active)
            bounds=np.concatenate(list(links.values()))
            row=dict(phase=step,fraction=f,torso_max_Nm=maxload,arm_gravity_fraction=arm_load,limit_violation_rad=max(excess,0.),self_hits=len(hits),x_min=bounds[:,0].min(),x_max=bounds[:,0].max(),width_m=bounds[:,1].ptp(),z_max=bounds[:,2].max())
            paths.append(row);seq.append(row)
            if f==0. and step=='unfold' or f==1. and step=='lift' or step!='straight' and j%2==0:
                idx='rest'if (step=='unfold' and f==0.)else 'high'if(step=='lift'and f==1.)else 'swept'
                image=images.setdefault(idx,np.zeros((4,129,129),np.uint8))
                outline(image,links,height,0.)
            if step!='straight':
                what='fold'if step=='unfold'else 'lean'
                key=images.setdefault(what,np.zeros((4,129,129),np.uint8))
                outline(key,links,height,0.)
                if step=='unfold' and f==1.:
                    box=images.setdefault('open',np.zeros((4,129,129),np.uint8))
                    outline(box,links,height,0.)
        ok=sum(v['self_hits']>0 for v in seq)
        info=dict(phase=step,steps=n,torso_Nm=max(v['torso_max_Nm']for v in seq),arm_fraction=max(v['arm_gravity_fraction']for v in seq),limit_excess=max(v['limit_violation_rad']for v in seq),self_samples=ok,max_width_m=max(v['width_m']for v in seq),max_height=max(v['z_max']for v in seq))
        summary.append(info)
        print('SEED',step,ok,[round(info[k],3)for k in ['torso_Nm','arm_fraction','limit_excess','max_width_m','max_height']],flush=True)
    print('SELF',collisions.most_common(3),flush=True)
    assert len(model.mesh)==39
    assert all(int(v.sum())>0 for v in images.values())
    print('MASKS',[(k,int(v.sum()))for k,v in images.items()],flush=True)
    dst.mkdir();table(dst/'poses.csv',paths);table(dst/'phases.csv',summary)
    np.savez_compressed(dst/'envelope.npz',**images)
    emit(dst/'motion.json',dict(standby=rest,open=base,pre=pre,touch=touch,close=close,lift=high))
    emit(dst/'summary.json',dict(commit=C,origin=profile['seed'],code=sha(Path(__file__)),standby=sha(R/'runtime_chair10_01/pose.json'),gravity=sha(ROOT/'scripts/wrist_bound.py'),files={p.name:sha(p)for p in dst.iterdir()},body_ceiling_Nm=limits,phases=summary,physical_execution_authorized=False,scope='Quasi-static model gravity only. Sampled URDF self-intersection review uses 39 triangle meshes, excluding wheel geometry. Swept hull four height bands in the local robot frame at 30 mm. Independent of static obstacles and target contacts. Straight is a counterfactual alternative.'))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
