"""First-frame RGB calibration of the three ACT crops. Does not read any simulator state.
Each camera and channel gets a monotone lookup table from its own first image.
Padding stays black; all subsequent queries reuse these nine tables.
"""
from pathlib import Path
import os,json,hashlib
import numpy as np

CAMERAS=('head_front','wrist_left','wrist_right')
WINDOWS=((42,182),(19,204),(19,204))
def histograms(images):
    assert images.shape==(3,224,224,3) and images.dtype==np.uint8
    return np.stack([[np.bincount(images[k,a:b,:,c].ravel(),minlength=256)
               for c in range(3)]for k,(a,b)in enumerate(WINDOWS)])
def build_tables(current,target):
    def cdf(x):
        return (x.cumsum(-1)-.5*x)/x.sum(-1,keepdims=True)
    x,y=cdf(current),cdf(target)
    tables=np.empty((3,3,256),np.uint8)
    for i in range(3):
        for c in range(3):
            valid=target[i,c]>0
            z=np.interp(x[i,c],y[i,c,valid],np.arange(256.)[valid])
            mask=current[i,c]>0
            # Outside the observed range, saturate gracefully near the calibration endpoints.
            z=np.interp(np.arange(256),np.flatnonzero(mask),z[mask])
            tables[i,c]=np.rint(z).clip(0,255).astype('u1')
    assert np.all(np.diff(tables.astype('i4'),axis=-1)>=0)
    return tables
def adapt(images,table):
    result=np.zeros_like(images)
    for i,(a,b) in enumerate(WINDOWS):
        for c in range(3):
            result[i,a:b,:,c]=table[i,c][images[i,a:b,:,c]]
    return result
def means(images):
    return [float(images[i,a:b].mean())for i,(a,b)in enumerate(WINDOWS)]
class Calibrator:
    def __init__(self,reference,digest,path):
        data=Path(reference).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest
        self.target=np.asarray(json.loads(data)['histograms'])
        self.path=Path(path)
        self.digest=digest
        self.tables=None
        self.count=0
    def __call__(self,images):
        if self.tables is None:self.tables=build_tables(histograms(images),self.target)
        result=adapt(images,self.tables)
        self.count+=1
        if self.count==1:
            with self.path.open('x') as f:json.dump(dict(before=means(images),after=means(result),frozen=True,reference=self.digest,
                 input_digest=hashlib.sha256(images.tobytes()).hexdigest(),tables=self.tables.tolist()),f)
        return result

def prepare():
    import h5py
    from dataset import read,save,sha,L,C
    source=C/'records/datasets/wb19c/manifest.json'
    entries=[row for row in read(source)if row['split']=='train']
    assert len(entries)==64 and all(r['asset']=='basket_woven'for r in entries)
    groups=[]
    for q in entries:
        with h5py.File(q['cache'],'r')as f:
            images=np.stack([f[k][0]for k in CAMERAS])
        for i,(a,b)in enumerate(WINDOWS):
            assert not images[i,:a].any() and not images[i,b:].any()
        groups.append(histograms(images))
    target=np.sum(groups,axis=0)
    save(L/'results/act_camera/train_reference.json',dict(histograms=target,cameras=CAMERAS,windows=WINDOWS,
         n=len(entries),manifest=sha(source),source='wb19c train only. First valid frame per demonstration. No test episode or label.'))
    print('reference ready',len(groups))
if __name__=='__main__': prepare()
