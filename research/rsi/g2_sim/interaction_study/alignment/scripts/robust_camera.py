"""Secondary CPU sensitivity test on RGB arrays. Never modifies locked prospective decisions."""
from dataset import *
from train import probs
from collections import Counter
import argparse

def feature(pic,method):
    if pic.shape!=(400,640,3):raise ValueError('bad camera geometry')
    crop=pic[150:,160:480,:].astype(np.int32)
    delta=crop[:,:,2]-crop[:,:,0]
    if method=='fixed':
        out=[]
        for threshold in (35,45,50,55,60,65):
            y,x=np.nonzero(delta>threshold)
            if not 10000<len(y)<78000:return np.full(30,np.nan)
            out.extend([y.mean(),x.mean(),len(y),y.std(),x.std()])
        return np.array(out)
    if method!='rank':raise ValueError(method)
    # Exact average of image moments over all pixel orders tied at each quantile.
    y,x=np.indices(delta.shape,dtype='f8')
    y=y.ravel()/250.;x=x.ravel()/320.
    z=(delta.ravel()+255)
    f=np.stack([np.bincount(z,weights=a,minlength=511)[::-1]for a in [np.ones(len(x)),x,y,x*x,y*y,x*y]])
    hist=f.cumsum(axis=1);out=[]
    for k in [25000,35000,40000,43000,45000,47000,50000,52000]:
        idx=np.searchsorted(hist[0],k)
        prior=hist[:,idx]-f[:,idx]
        v=(prior+f[:,idx]*((k-prior[0])/f[0,idx]))/k
        out.extend(v[1:])
    return np.array(out)
def load_calibration():
    pool={}
    for key in ['pair','wb19c','wb21k']:
        for q in read(RECORDS/'datasets'/key/'manifest.json'):
            if q['asset']==TARGET and q['split']=='train':pool.setdefault(tuple(q['xy_yaw']),q)
    paths=[Path(row['trial'])/'head_front_raw_probe.jpg' for row in pool.values()]
    stored=rows(L/'results/data01/calibration.csv')
    assert [sha(p)for p in paths]==[t['sha256']for t in stored]
    return np.array([cv2.imread(str(f))for f in paths]),np.array(list(pool))[:,:2]
def solve():
    images,y=load_calibration()
    x=np.array([feature(v,'rank')for v in images])
    scores={}
    for alpha in [.001,.01,.1,1.,10.,100.]:
        errs=[]
        for i in range(len(y)):
            mask=np.arange(len(y))!=i
            est=apply(fit(x[mask],y[mask],alpha),x[i])
            errs.append(10.*np.linalg.norm(y[i]-est))
        scores[alpha]=float(np.mean(errs))
    best=min(scores,key=scores.get)
    return dict(**fit(x,y,best),loo_mm=scores,alpha=best,training=len(y),
                scope='secondary in-domain photometric robustness, fixed 640x400 RGB standby only')
def perturb(img,mode):
    if mode=='original':return img
    a=img.astype('f')
    if mode=='dark':a*=.9
    elif mode=='bright':a*=1.1
    elif mode=='red_bias':a[:,:,2]+=5.
    elif mode=='gamma':a=255.*np.power(a/255.,1.1)
    elif mode=='noise':a+=np.random.default_rng(int(hashlib.sha256(img.tobytes()).hexdigest()[:8],16)).normal(0,2,a.shape)
    else:raise KeyError(mode)
    return np.clip(np.rint(a),0,255).astype('u1')
def decide_xy(est,model):
    valid=np.isfinite(est).all(1)
    p=probs(model['align_grpo'],est,model['align_ref']).mean(0)[:,1]
    return np.where(valid,(p>.5)&(np.linalg.norm(est,axis=1)>=model['dead_cm']),-1)
def experiment(out,prospective):
    out.mkdir(exist_ok=False)
    model=read(L/'results/fit01/weights.json')
    original=read(L/'results/data01/camera.json')
    if prospective:
        rank=read(L/'results/photo01/rank.json')
        q=read(L/'results/protocol/protocol.json')['cases']
        names=[t['id'] for t in q]
        files=[next((L/'results'/read(L/'results/pairs'/(k+'.json'))['direct']/'trials').rglob('head_front_raw_probe.jpg'))for k in names]
        y=np.array([t['start_cm'] for t in q]);data_seen=np.array([read(L/'results/decisions'/(k+'.json'))['estimated_cm']for k in names])
    else:
        rank=solve()
        q=read(X/'evaluation/wb19c/summary.json')
        images={v['id']:Path(v['trial'])/'head_front_raw_probe.jpg'for v in q}
        d=read(L/'results/data01/matrix.json');names=d['ids'];files=[images[k] for k in names]
        y=np.array(d['x_label_cm']);data_seen=np.array(d['x_rgb_cm'])
    save(out/'rank.json',rank)
    images=[cv2.imread(str(p))for p in files]
    measures=[];detail=[]
    clean_call=decide_xy(data_seen,model)
    for mode in ['original','dark','bright','red_bias','gamma','noise']:
        batch=[perturb(im,mode)for im in images]
        for kind,cal in [('fixed',original),('rank',rank)]:
            estimates=np.stack([apply(cal,feature(a,kind))for a in batch])
            if mode=='original' and kind=='fixed':assert np.allclose(estimates,data_seen)
            d=np.linalg.norm(estimates-y,axis=1)*10.
            valid=np.isfinite(d)
            dec=decide_xy(estimates,model)
            row=dict(test=mode,method=kind,n=len(names),valid=int(valid.sum()),rejected=int((~valid).sum()),
                  within_5mm=int((d<=5).sum()),valid_mae_mm=float(np.mean(d[valid])) if valid.any()else None,
                  valid_p95_mm=float(np.percentile(d[valid],95))if valid.any()else None,
                  valid_max_mm=float(np.max(d[valid]))if valid.any()else None,
                  diff_from_fixed_clean=int((dec!=clean_call).sum()))
            measures.append(row)
            print(mode,kind,row['within_5mm'],row['rejected'],round(row['valid_mae_mm']or 0.,2),row['diff_from_fixed_clean'])
            for i,key in enumerate(names):
                detail.append(dict(id=key,test=mode,method=kind,error_mm=d[i] if valid[i] else None,decision=int(dec[i])))
    table(out/'sensitivity.csv',measures);table(out/'sensor_individual.csv',detail)
if __name__=='__main__':
    import sys
    experiment(Path(sys.argv[1]),'--prospective'in sys.argv)
