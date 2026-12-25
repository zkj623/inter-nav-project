"""Frozen open-jaw template training and post hoc stress diagnostic, performed on the data volume."""
from vcommon import *
from source_geometry import demos
from self_check import Monitor,features,tensors
from audit_vision import frame
import h5py,cv2
def train(out):
    masks=np.load(V/'assets/mask_open.npy');fit=read(V/'assets/camera_bias.json')
    bank=[[],[]]
    for i,k,q,im,obj in demos(fit['training_ids'],[32,36,40,44,48,52,56,60,64,68]):
        for j in (0,1):bank[j].append(tensors(im[j]))
    raw=np.stack([features(z,m,b)for z,m,b in zip(bank,masks,fit['bias_px'])])
    assert raw.shape==(2,640,5)
    np.save(out,raw,allow_pickle=False)
    print('template',sha(out),'source',len(bank[0]),flush=True)
def check(model):
    measurements=[]; summary=[]
    refs=rows(V/'eval/ablation_frames.csv')
    tags=list(dict.fromkeys(z['job']for z in refs))
    for tag in tags:
        folder=V/'runs'/tag
        p=next((folder/'trials').rglob('episode.partial.hdf5'))
        sets=[(-2.,-2.),(-1.,-1.),(0.,0.),(1.,1.),(2.,2.),(-1.,1.),(1.,-1.)]
        scores={pair:[[],[]]for pair in sets}
        with h5py.File(p)as h:
            sel=np.flatnonzero(h['rgb_present'][:])
            for r in refs:
                if r['job']!=tag:continue
                step=int(r['k']);j=sel[step];img=frame(h,j)
                assert h['observations/qpos'][j][14:].max()<=-.72
                for pair in sets:
                    for i in (0,1):scores[pair][i].append(model.measure(img[i+1],i,pair[i]))
        for (a,b),(left,right) in scores.items():
            l,r=[model.estimate(np.mean(np.stack(count),0))for count in [left,right]]
            # A shift of the assumed calibration to the right induces a negative measured alignment update.
            valid=bool(min(l[2],r[2])>=.08 and min(l[3],r[3])>=.02)
            response='indeterminate' if not valid else 'warn' if max(abs(l[0]),abs(r[0]))>=.7 else'pass'
            measurements.append(dict(job=tag,du_left_px=a,du_right_px=b,n=len(left),inferred_left_px=-l[0],
                inferred_right_px=-r[0],left_score=l[2],right_score=r[2],gap_left=l[3],gap_right=r[3],
                max_error_px=max(abs(l[0]+a),abs(r[0]+b)),response=response))
        print(tag,measurements[-5],flush=True)
    for a,b in sets:
        obs=[x for x in measurements if x['du_left_px']==a and x['du_right_px']==b]
        assert len(obs)==8
        stats=dict(du_left_px=a,du_right_px=b,poses=len(obs),mean_max_error_px=np.mean([x['max_error_px']for x in obs]),
            worst_error_px=max(x['max_error_px']for x in obs),**{k:sum(x['response']==k for x in obs)for k in ['warn','pass','indeterminate']})
        summary.append(stats)
        print(a,b,stats['warn'],stats['pass'],stats['indeterminate'],round(stats['mean_max_error_px'],3),flush=True)
    table(V/'eval/hand_alignment.csv',measurements);table(V/'eval/hand_sensitivity.csv',summary)
if __name__=='__main__':
    cv2.setNumThreads(1)
    f=V/'eval/hand_template.npy'
    if not f.exists():train(f)
    check(Monitor(f))
