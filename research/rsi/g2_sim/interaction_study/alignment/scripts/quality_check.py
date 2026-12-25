from robust_camera import load_calibration,perturb
from dataset import *
from quality import observation
import sys
def main(dest,room):
    R=L/'results'
    ims,_=load_calibration()
    reference=float(np.median(ims.mean((1,2,3))))
    dev=float(np.median(ims.std((1,2,3))))
    cal=read(R/'photo01/rank.json')
    ref=dict(mean=reference,sd=dev,lo=reference*.75,hi=reference*1.25,min_contrast=dev*.5,
             note='Designed after seeing the S01 domain shift. Not prospective. No positive guarantee. Trigger multi-view RGB-D verification.')
    dest.mkdir(exist_ok=False)
    save(dest/'quality.json',ref)
    t=[]
    for scenario in [x['id'] for x in read(R/'protocol/protocol.json')['cases']]+room:
        job=scenario if scenario in room else read(R/'pairs'/(scenario+'.json'))['direct']
        paths=list((R/job).rglob('head_front_raw_probe.jpg'))
        assert len(paths)==1
        img=cv2.imread(str(paths[0]))
        for mode in (['original']if scenario in room else ['original','dark','bright','red_bias','gamma','noise']):
            a=observation(perturb(img,mode),cal,ref)
            t.append(dict(task=scenario,mode=mode,mean=a['image_mean'],sd=a['image_sd'],pass_gate=int(a['valid']),reason=a['reason']))
    table(dest/'exposure.csv',t)
    print('exposure',ref)
    print(Counter((r['reason'],r['mode']) for r in t))
    print([r for r in t if r['task']in room])
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2:])
