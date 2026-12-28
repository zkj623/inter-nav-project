"""A controlled alternative to the fixed axial-depth cap in perception.py.
Only enter with an explicit choice; no in-place modification of the reference.
"""
from pathlib import Path
import numpy as np,sys,os
import perception
from functools import partial
def sample(packet,frame=0,*,limit):
    with np.load(packet) as raw:
        z=raw['depth_m'].astype(float)
        intrinsics=raw['K'];rot=raw['camera_to_world'];eye=raw['eye']
    v,u=np.where(np.isfinite(z)&(z>.18)&(z<limit))
    camera=np.c_[u+.5,v+.5,np.ones(len(u))]@np.linalg.inv(intrinsics).T*z[v,u,None]
    p=camera@rot.T+eye
    good=(p[:,2]>.045)&(p[:,2]<1.15)
    return p[good],np.c_[u[good],v[good],np.full(good.sum(),frame)]
def set_limit(limit=6.):
    assert 4.5<=limit<=7.5
    perception.single_frame=partial(sample,limit=limit)
def check(root,name,task,dest):
    from local_scan import geometry,templates,LIB,save
    frames=root/name/'frames'/task
    grid=root.parent/'env/priors'/(task[:3]+'.npz')
    bank=templates(LIB,Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
    for i in sorted(frames.glob('v??.npz')):
        a=perception.single_frame(i);b=sample(i,limit=4.5)
        assert all(np.array_equal(q,z) for q,z in zip(a,b))
    for limit in (6.,):
        set_limit(limit)
        geo,six,range_check=geometry(frames,grid,bank)
        for g,h,v in zip(geo,six,range_check):
            m=g['multi']
            print(task,m['asset'],np.round(m['xy'],3),round(m['fit_m']*1000,2),len(g['views']),h['accepted'],flush=True)
        for k,data in zip(['geo','sixd','range'],[geo,six,range_check]):save(dest/k/(task+'.json'),data)
if __name__=='__main__':
    root=Path(os.environ['ROOT'])/'results'
    check(root,sys.argv[1],sys.argv[2],root/sys.argv[3])
