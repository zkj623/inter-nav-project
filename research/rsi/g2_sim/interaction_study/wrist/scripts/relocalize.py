"""Matched offline ablation of lateral sensing, not a physical policy score.
Use ONLY frozen reference controller's fresh camera recordings so tested variants see identical frames.
"""
from vcommon import *
from audit_vision import frame
from binocular import Binocular,mode
from wrist_servo import WristPosition
import cv2,h5py
from collections import Counter
root=V/'eval/localization'
def estimate(net,views,position,anchor,monocular):
    origin=np.asarray(anchor,dtype='f')
    _,c=net.pose(position)
    g=[net.gradients(x,j)for j,x in enumerate(views)]
    coarse=[net.search(j,c[j],origin,g[j],net.first) for j in range(2)]
    if any(a is None for a in coarse):return {}
    out={}
    for who,idx in [('left',[0]),('right',[1]),('pair',[0,1])]if monocular else [('raw_pair',[0,1])]:
        first=np.mean(np.stack([coarse[j][0]for j in idx]),0)
        shift,peak,gap=mode(net.first,first)
        candidate=origin+shift
        fine=[net.search(j,c[j],candidate,g[j],net.last)for j in idx]
        if all(t is not None for t in fine):
            s=np.mean(np.stack([r[0]for r in fine]),0)
            point,m,_=mode(net.last,s);candidate=candidate+point
        out[who]=dict(x=float(candidate[0]),y=float(candidate[1]),peak=peak,gap=gap)
    return out
def runjob(d,net,null):
    f=d/'vision_trace.jsonl'
    trace=[json.loads(s)['registration']for s in f.read_text().splitlines()]
    z=read(d/'summary.json')
    folder=d/'trials'/z['trial']
    actual=read(folder/'result.json')['settled_room_target']
    truth=1000.*(np.array(actual[:2])-net.origin[:2])
    sig=[]
    with h5py.File(folder/'episode.partial.hdf5')as h:
        for k,j in enumerate(np.flatnonzero(h['rgb_present'][:])):
            q=h['observations/qpos'][j];tex=trace[k]
            if not tex['locked']or not tex['last']['valid']:continue
            tcp=net.pose(q)[0]
            if q[14:].max()>-.72 or tcp[:,2,3].mean()<.439:break
            width=tcp[0,1,3]-tcp[1,1,3]
            if width<.365 or width>.588 or tcp[:,2,3].mean()>.518:continue
            rgb=frame(h,j)[1:]
            head=np.array(tex['residual_mm'])
            candidates=estimate(net,rgb,q,head,True)
            candidates.update(estimate(null,rgb,q,head,False))
            assert set(candidates)=={'left','right','pair','raw_pair'}
            y=dict(job=d.name,task=z['episode']['pose_group'],direction=z['vision_mode'][-1],k=k,height=float(tcp[:,2,3].mean()),
              x_true=truth[0],y_true=truth[1],head=float(head[1]-truth[1]),head_raw=float(tex['estimate_mm'][1]-truth[1]))
            for who,ob in candidates.items():
                y[who]=ob['y']-truth[1];y[who+'_margin']=ob['gap']
            sig.append(y)
    assert len(sig)>=4
    table(root/(d.name+'.csv'),sig)
    print(d.name,len(sig),*[round(np.mean([abs(q[v])for q in sig]),3)for v in ['head','raw_pair','left','right','pair']],flush=True)
def collect():
    records=[];allrows=[];allframes=[]
    fns=sorted(root.glob('base_?_s??t??_*.csv'))
    assert len(fns)==8
    for a in fns:
        y=rows(a);allframes.extend(y)
        for name in ['head','head_raw','raw_pair','left','right','pair']:
            err=np.array([float(z[name])for z in y])
            records.append(dict(task=y[0]['task'],direction=y[0]['direction'],sensor=name,n=len(err),signed_mean_mm=err.mean(),
                         mae_mm=np.mean(abs(err)),median_abs_mm=np.median(abs(err)),p95_mm=np.quantile(abs(err),.95),max_abs_mm=abs(err).max()))
    for name in ['head','head_raw','raw_pair','left','right','pair']:
        x=[r for r in records if r['sensor']==name]
        assert len(x)==8
        vals=np.array([float(t[name])for t in allframes])
        rec=dict(sensor=name,poses=len(x),frames=len(vals),mean_of_pose_mae_mm=np.mean([d['mae_mm']for d in x]),
             worst_pose_mae_mm=max(d['mae_mm']for d in x),all_frame_mae_mm=np.mean(abs(vals)),all_frame_p95_mm=np.quantile(abs(vals),.95),
             all_frame_bias_mm=float(vals.mean()))
        allrows.append(rec);print(rec)
    table(V/'eval/ablation_frames.csv',allframes);table(V/'eval/ablation_cases.csv',records)
    table(V/'eval/ablation_summary.csv',allrows)
if __name__=='__main__':
    cv2.setNumThreads(1);root.mkdir(exist_ok=True)
    net=Binocular(V/'assets');null=Binocular(V/'assets',calibrated=False)
    for f in sorted((V/'runs').glob('base_?_s??t??_*/audit.json')):
        if not (root/(f.parent.name+'.csv')).exists():runjob(f.parent,net,null)
    if '--complete'in sys.argv:collect()
