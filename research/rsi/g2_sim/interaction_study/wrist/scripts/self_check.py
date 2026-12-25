"""Diagnostic only. Estimate drift of the open gripper's own projection using a fixed edge template.
No outcome labels, basket pose or test-image training. This module is not imported by a controller.
"""
from pathlib import Path
import numpy as np,cv2
def tensors(x):
    g=cv2.GaussianBlur(np.log1p(x.astype('f').mean(2)),(3,3),.65)
    a=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
    b=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    power=a*a+b*b
    return np.stack([a*a,2.*a*b,b*b],axis=2)/(.05+power+.45*cv2.boxFilter(power,-1,(9,9)))[:,:,None]
def features(examples,mask,bias):
    # Only the visible hand at the known open posture should be stationary over arm movement.
    roi=cv2.dilate(mask,np.ones((11,11),'u1'))
    roi=cv2.warpAffine(roi,np.array([[1.,0.,bias[0]],[0.,1.,bias[1]]]),(224,224))
    roi[:99]=0;roi[199:]=0;roi[:,:5]=0;roi[:,219:]=0
    arr=np.stack(examples);avg=np.mean(arr,axis=0)
    cos2=avg[:,:,0]-avg[:,:,2];sin2=avg[:,:,1]
    coherence=np.hypot(cos2,sin2)
    angle=np.arctan2(sin2,cos2)*.5
    # Prefer near-vertical stable edges for horizontal calibration, downweight background.
    low=np.quantile(arr[:,:,:,0]+arr[:,:,:,2],.20,axis=0)
    value=coherence*low*(.28+.72*np.cos(angle)**2)*roi
    y,x=np.unravel_index(np.argsort(value.ravel())[::-1][:640],value.shape)
    a=angle[y,x];w=value[y,x];score=w/w.sum()
    assert np.isfinite(score).all()and (w>.001).sum()>80
    return np.column_stack([x,y,np.cos(a),np.sin(a),score]).astype('f')
class Monitor:
    def __init__(self,path):
        self.templates=np.load(path,allow_pickle=False)
        grid=np.arange(-4.,4.01,.5)
        self.grid=np.array([(x,y)for x in grid for y in np.arange(-2.,2.01,.5)],dtype='f')
    def measure(self,view,j,model_shift=0.):
        x,y,u,v,w=self.templates[j].T
        p=np.column_stack([x,y])+np.array([model_shift,0.],dtype='f')
        maps=self.grid[:,None,:]+p[None,:,:]
        data=cv2.remap(tensors(view),maps,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        weight=w*(data[...,0]*u*u+data[...,1]*u*v+data[...,2]*v*v)
        cost=weight.sum(1)
        return cost
    def estimate(self,cost):
        assert cost.shape==(len(self.grid),)
        best=int(np.argmax(cost));xy=self.grid[best]
        d2=((self.grid-xy)**2).sum(1)
        centered=np.exp((cost-cost[best])*90.)*(d2<=1.51**2)
        step=centered@self.grid/centered.sum()
        gap=cost[best]-np.max(cost[abs(self.grid[:,0]-xy[0])>=2.])
        return np.array([*step,float(cost[best]),float(gap)])
