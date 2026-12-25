"""Re-register the visible basket rim and handle using observations from both wrists.
Input coordinates use the same 224px alignment as the running ACT server. No frame number or scene input.
"""
from rim_edges import Edges,candidates
import cv2,json,time
from pathlib import Path
import numpy as np
def mode(xy,score):
    k=int(score.argmax());peak=float(score[k]);d2=((xy-xy[k])**2).sum(-1)
    m=d2<=12.25
    w=np.exp(98.*(score[m]-peak))
    p=w@xy[m]/w.sum()
    gap=peak-float(np.max(score[d2>=49]))if np.any(d2>=49)else 0.
    return p,peak,gap

class Binocular(Edges):
    def __init__(self,assets,calibrated=True):
        super().__init__(assets,2)
        assets=Path(assets)
        with np.load(assets/'rim.npz')as r:
            self.xyz=r['xyz'];self.tris=np.ascontiguousarray(r['tris'].astype('i4'));self.labels=np.ones(len(self.tris),'i4')
            self.origin[2]=float(r['z'])
        bias=json.loads((assets/'camera_bias.json').read_text())['bias_px']
        self.bias=np.asarray(bias,'f')if calibrated else np.zeros((2,2),'f')
        self.first=candidates(20.,2.5);self.last=candidates(4.,1.)
    def search(self,j,T,anchor,scene,shifts):
        reference=self.contour(j,T,anchor)
        if reference is None:return None
        xyz,uv,normal,top=reference
        uv=uv+self.bias[j]
        # Sample along the calibrated normal; bound cost even on heavily occluded cases.
        if len(xyz)>950:
            m=np.arange(0,len(xyz)-.1,len(xyz)/950).astype(int)[:950]
            xyz,uv,normal,top=xyz[m],uv[m],normal[m],top[m]
        p=self.pixels(j,T,xyz)[:,:2]
        # Evaluate the full projective depth denominator; first-order change of lens distortion.
        jac=np.stack([(self.pixels(j,T,xyz+np.eye(3)[k]*.0005)[:,:2]-
                       self.pixels(j,T,xyz-np.eye(3)[k]*.0005)[:,:2])for k in [0,1]]).astype('f')
        points=(shifts@jac.reshape(2,-1)).reshape(len(shifts),len(uv),2)
        depth=-((xyz-T[:3,3])@T[:3,2]).astype('f')
        ratio=1.-(shifts@T[:2,2].astype('f'))[:,None]*.001/np.maximum(.025,depth)[None]
        support=uv[None]+points/np.maximum(ratio[:,:,None],.5)
        a=cv2.remap(scene,np.ascontiguousarray(support,dtype='f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        n=normal;mag=a[:,:,0]*n[:,0]**2+a[:,:,1]*n[:,0]*n[:,1]+a[:,:,2]*n[:,1]**2
        def evidence(select):
            # The normalization avoids rewarding candidates with a few fortuitous edges.
            count=a[:,:,3][:,select].sum(1)
            return mag[:,select].sum(1)/(count+.03*select.sum()+2),count
        rim,cr=evidence(~top);loop,cl=evidence(top)
        w=cl/(cl+cr+1.)
        weight=(.70*w+.3*.3).clip(0,.55)
        val=rim*(1.-weight)+loop*weight
        return val,cr+cl,rim,loop
    def register(self,views,actual,initial,refine=True):
        start=time.perf_counter()
        tcp,eyes=self.pose(actual)
        fields=[self.gradients(views[j],j)for j in range(2)]
        origin=np.asarray(initial,dtype='f')
        def evaluate(anchor,xys):
            return [self.search(j,eyes[j],anchor,fields[j],xys)for j in (0,1)]
        coarse=evaluate(origin,self.first)
        if any(x is None for x in coarse):return None
        private=[]
        for j in (0,1):
            score,count,rim,loop=coarse[j]
            coord,p,gap=mode(self.first,score)
            pk=int(score.argmax())
            private.append(dict(x=float(origin[0]+coord[0]),y=float(origin[1]+coord[1]),peak=p,gap=gap,
                 support=float(count[pk]),rim=float(rim[pk]),loop=float(loop[pk])))
        mean=.5*(coarse[0][0]+coarse[1][0])
        correction,peak,gap=mode(self.first,mean)
        initial_xy=origin+correction
        crude=initial_xy.copy()
        if refine:
            fine=evaluate(initial_xy,self.last)
            if all(x is not None for x in fine):
                point,m,_=mode(self.last,.5*(fine[0][0]+fine[1][0]))
                initial_xy=initial_xy+point
        return dict(estimate=initial_xy.astype('f8').tolist(),coarse=crude.astype('f8').tolist(),peak=peak,gap=gap,
            clipped=bool(np.max(abs(correction))>18.75),left=private[0],right=private[1],
            midpoint=(1000*(tcp[:,:2,3].mean(0)-self.origin[:2])).tolist(),height=float(tcp[:,2,3].mean()),
            ms=(time.perf_counter()-start)*1000.)
