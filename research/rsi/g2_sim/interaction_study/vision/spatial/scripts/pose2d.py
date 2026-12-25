"""Upright basket, known floor and heading. Only camera input enters pose scoring.
Offline calibrated template grid around the ACT reference. No scene or task arguments.
"""
import numpy as np
import cv2
class Finder:
    def __init__(self,path):
        data=np.load(path,allow_pickle=False)
        self.xy=data['xy']
        self.nominal=data['nominal']
        self.bounds=data['bounds']
        m=data['masks'].astype('uint8')
        n,h,w=m.shape
        self.shape=(h,w)
        self.masks=m[:,1::2,1::2].reshape(n,-1).astype(np.float32)
        self.area=self.masks.sum(1)
        # Dense oriented outer contours. Use a fixed count for each candidate.
        samples=[]
        N=176
        for mat in m:
            curve=max(cv2.findContours(mat,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea).reshape(-1,2).astype('f')
            pp=np.roll(curve,-3,axis=0)-np.roll(curve,3,axis=0)
            step=np.linalg.norm(curve-np.roll(curve,1,axis=0),axis=1)
            lengths=np.cumsum(step)
            ids=np.searchsorted(lengths,(np.arange(N)+.5)*(lengths[-1]/N))
            loc=curve[ids]
            vec=pp[ids][:,::-1]*[1,-1]
            vec=vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),.001)
            samples.append(np.hstack([loc,vec]))
        pts=np.stack(samples).astype('f')
        self.ix=pts[:,:,1].astype(int)*w+pts[:,:,0].astype(int)
        self.nx,self.ny=pts[:,:,2],pts[:,:,3]
        self.mode=np.unique(self.xy[:,0]).size,np.unique(self.xy[:,1]).size
        assert self.mode[0]*self.mode[1]==n
    def scores(self,image,p):
        lo,hi,l,r=self.bounds
        pic=image[lo:hi,l:r].astype(np.float32)
        a=cv2.GaussianBlur(np.log1p(pic.mean(2)),(3,3),.62)
        gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3)
        gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
        # Orientation matching permits dark-on-light and light-on-dark boundaries.
        xx=gx.ravel()[self.ix]
        yy=gy.ravel()[self.ix]
        dot=(xx*self.nx+yy*self.ny)**2
        power=xx*xx+yy*yy
        line=(dot/(power+.05)).mean(1)
        local=cv2.boxFilter(gx*gx+gy*gy,-1,(9,9))
        contrast=(dot/(power+local.ravel()[self.ix]+.05)).mean(1)
        # Foreground agreement in the bounded crop, averaged with the boundary evidence.
        z=cv2.resize(p.astype('f'),(224,224),interpolation=cv2.INTER_LINEAR)[lo:hi,l:r][1::2,1::2].ravel()
        inter=self.masks@z
        iou=inter/(self.area+z.sum()-inter+1.)
        return np.stack([line,contrast,iou])
    def estimate(self,values,coef=(.35,1.,.25)):
        ev=np.array(coef,dtype='f')@values
        smooth=cv2.GaussianBlur(ev.reshape(self.mode),(5,5),.88).ravel()
        peak=int(np.argmax(smooth))
        center=self.xy[peak]
        dist2=((self.xy-center)**2).sum(1)
        use=dist2<=64
        w=np.exp(145*(smooth[use]-smooth[peak]))
        estimate=w@self.xy[use]/w.sum()
        gap=smooth[peak]-smooth[dist2>=20**2].max()
        return estimate,float(smooth[peak]),float(gap),float(values[2,peak])
