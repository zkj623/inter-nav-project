"""Offline, sensor-only open-hand alignment check. It never sends commands or edits a model.
The optional perturbation arguments are for the provided sanity test only.
"""
from pathlib import Path
import numpy as np,cv2,json,sys
from self_check import Monitor
from rim_common import Rig
def measure(path,root=None,stress=(0.,0.)):
    root=Path(__file__).resolve().parent if root is None else Path(root)
    assets=root/'assets'
    monitor=Monitor(assets/'hand_template.npy')
    camera=Rig(assets)
    nominal=json.loads((assets/'template_calibration.json').read_text())['bias_px']
    active=json.loads((assets/'camera_bias.json').read_text())['bias_px']
    offsets=(np.asarray(active)-np.asarray(nominal))[:,0]+np.array(stress)
    costs=[[],[]]
    with np.load(path,allow_pickle=False)as clip:
        images=clip['rgb'];q=clip['qpos']
        assert images.dtype==np.uint8 and images.shape==(len(q),3,224,224,3)and q.shape[1:]==(16,)
        for u,joints in enumerate(q):
            if not np.isfinite(joints).all():raise ValueError('non-finite joint')
            if max(joints[14:])>-.72:break
            pose=camera.pose(joints)[0]
            if not (.439<=pose[:,2,3].mean()<=.518 and .365<=pose[0,1,3]-pose[1,1,3]<=.588):continue
            for j in [0,1]:costs[j].append(monitor.measure(images[u,j+1],j,offsets[j]))
    if min(map(len,costs))<4:return dict(status='indeterminate',reason='need four open-hand observations in the workspace',frames=len(costs[0]))
    readings=[monitor.estimate(np.mean(np.stack(v),0))for v in costs]
    x_l,x_r=[-float(item[0])for item in readings]
    quality=min(float(item[2])for item in readings)
    gap=min(float(item[3])for item in readings)
    ok=quality>=.08 and gap>=.02
    status=('warn' if max(abs(x_l),abs(x_r))>=.7 else 'pass')if ok else'indeterminate'
    return dict(status=status,frames=len(costs[0]),left_px=x_l,right_px=x_r,lowest_score=quality,lowest_margin=gap,
        test_offsets=list(stress),modified_calibration=False)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--clip',type=Path,default=Path(__file__).resolve().parent/'sensor_example.npz')
    p.add_argument('--test-du',type=float,nargs=2,default=(0.,0.),help='sensitivity demo only, left/right horizontal projection offset, px')
    o=p.parse_args();cv2.setNumThreads(1)
    print(json.dumps(measure(o.clip,stress=o.test_du),allow_nan=False))
