"""Post-hoc camera-calibration sensitivity. Keep measured wrist images and q identical.
No angle or pixel bias selected using this output is applied to a scored controller.
"""
from vcommon import *
from audit_vision import frame
from wrist_servo import WristPosition
from binocular import Binocular
import cv2,h5py
OFFSETS=[(0,0),(-2,-2),(-1,-1),(.5,.5),(1,1),(2,2),(1,0),(0,1),(-1,1),(1,-1)]
def run():
    cv2.setNumThreads(1)
    refs=rows(V/'eval/ablation_frames.csv')
    tags=list(dict.fromkeys(z['job']for z in refs))
    assert len(tags)==8 and len(refs)==109
    net=Binocular(V/'assets')
    calibrated=net.bias.copy()
    records=[]
    for tag in tags:
        folder=V/'runs'/tag
        inp=[json.loads(s)['registration']for s in (folder/'vision_trace.jsonl').read_text().splitlines()]
        p=next((folder/'trials').rglob('episode.partial.hdf5'))
        with h5py.File(p)as h:
            sel=np.flatnonzero(h['rgb_present'][:])
            for r in refs:
                if r['job']!=tag:continue
                j=int(r['k'])
                image=frame(h,sel[j])[1:]
                q=h['observations/qpos'][sel[j]]
                anchor=np.asarray(inp[j]['residual_mm'])
                for dx,dy in OFFSETS:
                    net.bias=calibrated.copy()
                    net.bias[:,0]+=[dx,dy]
                    m=net.register(image,q,anchor)
                    assert m is not None
                    error=m['estimate'][1]-float(r['y_true']);reason=WristPosition.quality(m)
                    if dx==dy==0:assert abs(error-float(r['pair']))<.0005
                    records.append(dict(job=tag,k=j,du_left_px=dx,du_right_px=dy,accepted=int(reason=='accepted'),
                          reason=reason,signed_error_y_mm=error,absolute_error_y_mm=abs(error),gap=m['gap']))
        print(tag,'processed',len(records),flush=True)
    out=[]
    for dx,dy in OFFSETS:
        t=[v for v in records if v['du_left_px']==dx and v['du_right_px']==dy]
        mae=[np.mean([a['absolute_error_y_mm']for a in t if a['job']==k])for k in tags]
        bias=[np.mean([a['signed_error_y_mm']for a in t if a['job']==k])for k in tags]
        m=dict(du_left_px=dx,du_right_px=dy,n=len(t),accepted=sum(a['accepted']for a in t),pose_mean_abs_y_mm=float(np.mean(mae)),
               pose_mean_bias_y_mm=float(np.mean(bias)),max_pose_mae_mm=float(max(mae)),p95_all_mm=float(np.quantile([a['absolute_error_y_mm']for a in t],.95)))
        out.append(m);print(m,flush=True)
    table(V/'eval/calibration_stress_frames.csv',records)
    table(V/'eval/calibration_stress.csv',out)
if __name__=='__main__':run()
