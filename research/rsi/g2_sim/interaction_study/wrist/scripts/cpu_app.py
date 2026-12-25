"""Self-contained CPU demo. Measured RGB and q only. Outputs are never sent to hardware."""
import argparse,sys,json
from pathlib import Path
import torch,numpy as np,cv2
HERE=Path(__file__).resolve().parent
from wrist_cpu import WristACT
from span_cpu import SpanACT
from cross_cpu import CrossTrackACT
from demo_actor import VisualACT
def build(variant='servo',root=HERE,verify=False):
    root=Path(root)
    if variant=='prior':return VisualACT(root)
    if variant=='base':return CrossTrackACT(root,root,verify)
    if variant in ('bound','guard'):return SpanACT(root,root,root,variant,verify)
    if variant not in ('servo','once'):raise ValueError('unknown method')
    return WristACT(root,root,root,variant,verify)
def demo():
    p=argparse.ArgumentParser()
    p.add_argument('--clip',type=Path,default=HERE/'sensor_example.npz')
    p.add_argument('--mode',choices=['servo','once','base','prior','guard','bound'],default='servo')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3);cv2.setNumThreads(1)
    actor=build(args.mode,verify=args.verify);actor.reset()
    with np.load(args.clip,allow_pickle=False)as s:
        assert set(s)=={'rgb','qpos'}
        rgb,q=s['rgb'],s['qpos']
    assert len(rgb)==len(q) and len(q)>0
    changed=[];seen=[];last=None
    for i,(x,j)in enumerate(zip(rgb,q)):
        target,log=actor.predict(x,j)
        assert target.shape==(50,16)and np.isfinite(target).all()
        if args.mode in ('servo','once','guard'):
            w=log['wrist']
            if w['observation']is not None:seen.append(i)
            if abs(w['adjustment_mm']-w['delta_before'])>1.e-7:changed.append(i)
            if w['frozen']:assert not w['used']and w['delta_before']==w['adjustment_mm']
            last=w['adjustment_mm']
    print(json.dumps(dict(mode=args.mode,calls=len(q),queries_with_wrist=len(seen),changed_indices=changed,
          terminal_trim_mm=last,shape=list(target.shape),actuation=False)))
if __name__=='__main__':demo()
