"""Offline calibration of the projection bank, WITHOUT any indoor validation rooms."""
from vcommon import *
import numpy as np, cv2, project, time
from itertools import product
import multiprocessing as mp
A=V/'spatial'
# Fixed head, upright basket, known floor and yaw. No real target pose is read here.
nominal=R/'station_nominal_90_v1/init/basket_woven.json'
def project_one(pair):
    x,y=pair
    pose=[cx+x/1000.,cy+y/1000.,-.0004,2**-.5,0.,0.,2**-.5]
    return project.render(joints,pose,.0404)[0]==1
def build():
    global cx,cy,joints
    cfg=read(nominal)['plans'][0]
    print('source',nominal,cfg['object_position'])
    cx,cy=cfg['object_position'][:2]
    assert abs(cx-.62248)<.001 and abs(cy)<.001
    joints={**cfg['q_start'],**cfg['fixed_body']}
    project.initialize();cv2.setNumThreads(1)
    t=time.time(); poses=np.asarray(list(product(range(-70,71,2),range(-48,49,2))),dtype=np.float32)
    with mp.get_context('fork').Pool(4)as p:
        masks=np.array(list(p.imap(project_one,poses,chunksize=16)))
    every=masks.any(0);yy,xx=np.where(every)
    bounds=[yy.min()-7,yy.max()+8,xx.min()-7,xx.max()+8]
    lo,hi,left,right=bounds
    print('limits',bounds, time.time()-t)
    assert lo>=42 and left>0 and right<224 and hi<196
    out=A/'policies/grid.npz';assert not out.exists()
    np.savez_compressed(out,xy=poses,masks=masks[:,lo:hi,left:right],bounds=bounds,nominal=[cx,cy])
    print('hash',sha(out),'time',time.time()-t)
    # Export arm kinematic chains directly from the same URDF, common body transformation only.
    kin=project.kin
    names=[k for s in ('l','r')for k in kin.by_name if f'arm_{s}_joint' in k and kin.by_name[k]['kind']!='fixed']
    assert len(names)==14
    start=kin.fk(joints)
    fk={}
    for s in ('l','r'):
        group=[k for k in names if 'arm_'+s in k]
        mount=start[kin.by_name[group[0]]['parent']]
        chain=[]
        for i,name in enumerate(group):
            j=kin.by_name[name]
            before=kin.by_name[group[i-1]]['child'] if i else j['parent']
            tf=np.linalg.inv(start[before])@start[j['parent']]@j['origin']
            chain.append(dict(name=name,origin=tf,axis=j['axis'],low=j['lower'],high=j['upper']))
        last=np.linalg.inv(start[j['child']])@start[f'arm_{s}_end_link']
        fk[s]=dict(mount=mount,chain=chain,last=last)
    save(A/'policies/arms.json',dict(urdf=sha(TR/'generated/g2_crs_omnipicker.urdf'),arms=fk,reference=sha(nominal),tcp=cfg['tcp']))
    print('ready',names,flush=True)
if __name__=='__main__':build()
