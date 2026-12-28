"""Use the identical stream, extending the cut-off in both proposal and ray checks.
The 6 m value is an idealized simulation setting and is never a hardware guarantee.
Only this process loads the alternate sampler. No task labels enter this file.
"""
from pathlib import Path
import sys,numpy as np
import perception,local_scan,range_fine
from long_depth import set_limit
from walk_fusion import prepare_walk,infer_walk,read,save,sha,R
def camera(file,stride=3,limit=6.):
    with np.load(file) as z:
        k=z['K'];rot=z['camera_to_world'];eye=z['eye'];d=z['depth_m']
    j=stride//2
    y,x=np.mgrid[j:d.shape[0]:stride,j:d.shape[1]:stride]
    keep=(d[y,x]>.18)&(d[y,x]<limit)&np.isfinite(d[y,x])
    y,x=y[keep],x[keep]
    ray=(np.c_[x+.5,y+.5,np.ones(len(x))]@np.linalg.inv(k).T)@rot.T
    return eye,ray,d[y,x].astype(float)
def configure():
    from long_depth import sample
    for item in [R/'local_walk01/frames/S05-T02/v22.npz',R/'local_walk01/frames/S01-T02/v00.npz']:
        for stride in [1,3]:
            ref=range_fine.read_cam(item,stride)
            expected=camera(item,stride,4.5)
            assert all(np.array_equal(q,z) for q,z in zip(ref,expected))
        assert all(np.array_equal(q,z) for q,z in zip(perception.single_frame(item),sample(item,limit=4.5)))
    set_limit(6.)
    local_scan.read_cam=camera
def check(dest,sid):
    ref=R/'local_walk01/index'/(sid+'.json')
    assert read(ref)==read(dest/'index'/ref.name)
    logs=[]
    for a in read(ref)['groups']:
        b=read(dest/'frames'/a['task']/'complete.json')
        assert a['inputs']==b['inputs']
        logs.append(dict(task=a['task'],frame_index=sha(dest/'frames'/a['task']/'complete.json'),reference=sha(R/'local_walk01/frames'/a['task']/'complete.json')))
    assert all(x['frame_index']==x['reference'] for x in logs)
    save(dest/'pairs'/ref.name,dict(rooms=sid,protocol=sha(Path(__file__)),sampler=sha(Path(__file__).with_name('long_depth.py')),limit_m=6.,records=logs))
if __name__=='__main__':
    dest=Path(sys.argv[2]).resolve()
    assert dest.parent==R and dest.name.startswith('local_far')
    configure()
    if sys.argv[1]=='prepare':
        for room in sys.argv[3:]:
            prepare_walk(dest,'walk',[room]);check(dest,room)
    elif sys.argv[1]=='infer':
        for room in sys.argv[4:]:
            assert read(dest/'pairs'/(room+'.json'))['protocol']==sha(Path(__file__))
        infer_walk(dest,int(sys.argv[3]),sys.argv[4:])
    else:raise ValueError(sys.argv[1])
