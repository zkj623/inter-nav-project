"""Post-training independent segmentation report over ALL held-out frames.
Evaluation only. No optimization or changes to policies. No physics launches.
"""
from vcommon import *
from vis import Segmenter,valid,randomize
import torch
import torch.nn.functional as F
@torch.inference_mode()
def run():
    torch.manual_seed(86173)
    torch.set_num_threads(4)
    base=V/'assets/demos'
    net=Segmenter()
    net.load_state_dict(torch.load(V/'models/seg01/seg3200.pt',map_location='cpu',weights_only=True)['model'])
    net.eval()
    load=lambda s:np.load(base/(s+'.npy'),mmap_mode='r',allow_pickle=False)
    x,y,tr,src=map(load,['rgb','seg','train','source'])
    val=np.flatnonzero(tr==0);assert len(val)==678 and len(set(src[val]))==3 and not set(src[val]).intersection(src[tr>0])
    validpix=valid('cpu')
    counts={}
    for a in range(0,len(val),6):
        sel=val[a:a+6]
        inp=torch.as_tensor(x[sel]).reshape(-1,224,224,3).permute(0,3,1,2).float()/255.
        gt=torch.as_tensor(y[sel]).reshape(-1,112,112).long()
        ids=torch.arange(3).repeat(len(sel))
        v=validpix[ids]
        valid_out=F.avg_pool2d(v,2)[:,0]>.5
        for name,im in [('clean',inp),('shift',randomize(inp,gt,v)),('blank',torch.zeros_like(inp))]:
            p=net(im,ids,v).argmax(1)
            for i in range(len(im)):
                pair=3*gt[i][valid_out[i]]+p[i][valid_out[i]]
                for source in [str(src[sel[i//3]]),'all']:
                    for camera in [cams[i%3],'all']:
                        key=(name,source,camera)
                        if key not in counts:counts[key]=np.zeros((3,3),np.int64)
                        counts[key]+=torch.bincount(pair,minlength=9).numpy().reshape(3,3)
    records=[]
    for (domain,source,camera),c in counts.items():
        if source!='all' and camera!='all':continue
        iou=c.diagonal()/np.maximum(1,c.sum(0)+c.sum(1)-c.diagonal())
        records.append(dict(input=domain,trajectory=source,camera=camera,frames=len(val)if source=='all'else sum(str(x)==source for x in src[val]),
                   correct_pixels=int(c.trace()),pixels=int(c.sum()),basket_iou=iou[1],robot_iou=iou[2],background_iou=iou[0],seed=86173))
        if source==camera=='all':print(records[-1],flush=True)
    table(V/'eval/seg_validation_all.csv',records)
if __name__=='__main__':run()
