"""Source-domain pose sanity checks. Distortion augmentations choose no test frame."""
from vcommon import *
import numpy as np,torch,cv2
from vis import Segmenter,valid
from pose2d import Finder
A=V/'spatial'
def source():
    bank=Finder(A/'policies/grid.npz')
    src=V/'assets/demos'
    names=np.load(src/'source.npy')
    train=np.load(src/'train.npy')
    im=np.load(src/'rgb.npy',mmap_mode='r')
    rng=np.random.default_rng(732)
    for z in np.unique(names):
        i=next(iter(np.flatnonzero(names==z)))
        # Only source training trajectories. Keep three validation trajectories held out.
        if not train[i]:continue
        a=np.load(V/'cache'/('demo%03d.npz'%z))
        pose=a['objects'][0]
        diff=(pose[:2]-bank.nominal)*1000
        if abs(diff[0])>69 or abs(diff[1])>46:continue
        pic=im[i,0].copy()
        assert np.array_equal(pic,a['images'][0,0])
        f=pic.astype('f')/255.
        for k,type_ in enumerate(['clean','low','ultra']):
            if k:
                y=(.35+rng.random((1,1,3)))*f**(rng.random()*.75+.8)
                x=(255*y*(.015 if k==1 else .0035)+rng.standard_normal(y.shape)*.16).round().clip(0,255).astype('uint8')
            else:x=pic
            yield str(z),type_,x,diff
    for name in ['nominal','s02','s06']:
        p=V/'assets'/('teacher' if name=='nominal'else'aux')/(name+'.npz')
        with np.load(p)as f:imgs=f['images'][:10,0].copy()
        for i,x in enumerate(imgs):yield name+'_'+str(i),'aux',x,np.zeros(2)
def check(out):
    torch.set_num_threads(3);cv2.setNumThreads(1)
    v=valid('cpu')
    s=Segmenter()
    s.load_state_dict(torch.load(V/'models/seg01/seg3200.pt',map_location='cpu',weights_only=True)['model']);s.eval()
    bank=Finder(A/'policies/grid.npz')
    events=list(source())
    print('count',len(events))
    rows=[]
    for start in range(0,len(events),10):
        batch=events[start:start+10]
        images=torch.as_tensor(np.stack([x[2]for x in batch])).permute(0,3,1,2).float()/255.
        ids=torch.zeros(len(images),dtype=torch.long)
        prob=s(images,ids,v[ids]).softmax(1)[:,1].numpy()
        for (z,k,img,true),p in zip(batch,prob):
            values=bank.scores(img,p)
            for kind,coef in [('edge',(.35,1,0)),('mask',(0,0,1)),('combo',(.35,1,.25))]:
                xy,peak,gap,iou=bank.estimate(values,coef)
                rows.append(dict(clip=z,variant=k,method=kind,x_mm=true[0],y_mm=true[1],ex=xy[0],ey=xy[1],
                                 diff_mm=np.linalg.norm(true-xy),peak=peak,gap=gap,iou=iou))
    table(A/'tests'/(out+'.csv'),rows)
    for k in ['clean','low','ultra','aux']:
        for m in ['edge','mask','combo']:
            t=[x for x in rows if x['variant']==k and x['method']==m]
            a=np.array([x['diff_mm']for x in t])
            print(k,m,len(t),'err',np.round(np.quantile(a,[.5,.9,1.]),1),'gap',round(np.mean([x['gap']for x in t]),3))
            if k=='aux':print([(x['clip'],round(x['ex'],1),round(x['ey'],1),round(x['gap'],3))for x in t[::5]])
if __name__=='__main__':
    with torch.inference_mode():check(sys.argv[1])
