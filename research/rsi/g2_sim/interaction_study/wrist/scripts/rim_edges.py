"""Two-camera local CAD registration of the rim and upper loop in distorted ACT inputs.
Only receives two 224x224 wrist RGBs, forward kinematics and the current target guess.
"""
from pathlib import Path
import cv2,numpy as np,ctypes
from rim_common import Rig

def candidates(radius=18.,step=3.):
    xy=np.arange(-radius,radius+.01,step)
    return np.stack(np.meshgrid(xy,xy,indexing='xy'),-1).reshape(-1,2).astype('f')
def maximum(xy,s):
    pick=int(s.argmax())
    d2=np.square(xy-xy[pick]).sum(1)
    good=d2<=5.**2
    w=np.exp(100.*(s[good]-s[pick]))
    point=w@xy[good]/max(w.sum(),1.e-9)
    confidence=float(s[pick]-np.max(s[d2>=9.**2]))
    outside=np.abs(point)>=np.abs(xy).max(0)-1.5
    return point,confidence,float(s[pick]),bool(outside.any())

class Edges(Rig):
    def __init__(self,assets,sampling=2):
        super().__init__(assets)
        self.s=int(sampling)
        self.mask=np.load(Path(assets)/'mask_open.npy')
        self.valid=[]
        self.cal=[]
        self.labels=np.ones(len(self.tris),np.int32)
        self.library=ctypes.CDLL(str(Path(assets)/'raster.so'));self.raster=self.library.paint
        p=ctypes.c_void_p;n=ctypes.c_int
        self.raster.argtypes=[p,p,n,p,p,p,n,n];self.raster.restype=None
        self.tris=np.require(self.tris,dtype=np.int32,requirements=['C'])
        for j in range(2):
            m=1.-cv2.dilate(self.mask[j],np.ones((5,5),np.uint8)).astype('f')
            m[:23]=0;m[199:]=0;m[:,:5]=0;m[:,219:]=0
            self.valid.append(m)
            fx,fy,cx,cy=self.K[j];self.cal.append(np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]))
    def contour(self,j,T,anchor):
        s=self.s;w=224*s
        center=self.origin+np.r_[anchor,0.]/1000.
        uv=self.pixels(j,T,self.xyz+center)
        uv[:,:2]=(uv[:,:2]+.5)*s
        uv=np.require(uv,dtype='f',requirements=['C'])
        z=np.zeros((w,w),'f');flags=np.zeros((w,w),'u1')
        self.raster(uv.ctypes.data,self.tris.ctypes.data,len(self.tris),self.labels.ctypes.data,z.ctypes.data,flags.ctypes.data,w,w)
        z=1./np.maximum(z,1.)
        # Select the near side of visible depth discontinuities only.
        threshold=.018
        m=(cv2.dilate(z,np.ones((3,3),'u1'))-z>threshold)&(z>.035)&(z<.55)
        y,x=np.where(m)
        if len(x)<12:return None
        d=z[y,x].astype(float)
        proj=np.stack([(x+.5)/s/.35-.5,((y+.5)/s-19)*528./185.-.5],axis=1)
        pts=cv2.undistortPoints(proj.reshape(-1,1,2),self.cal[j],self.D[j]).reshape(-1,2)
        rays=np.column_stack([pts[:,0],-pts[:,1],-np.ones(len(pts))])
        xyz=(rays*d[:,None])@T[:3,:3].T+T[:3,3]
        rel=xyz-center
        side=1.-2.*j
        keep=(rel[:,1]*side>.077)&(rel[:,2]>.315)&(abs(rel[:,0])<.161)
        keep&=(x>3*s)&(x<221*s)&(y>22*s)&(y<202*s)
        x=x[keep];y=y[keep];xyz=xyz[keep];d=d[keep]
        if len(x)<18:return None
        # A local depth jump gives an outward image normal.
        r=s+1
        dx,dy=np.meshgrid(np.arange(-r,r+1),np.arange(-r,r+1))
        dx,dy=dx.ravel()[None],dy.ravel()[None]
        delta=z[y[:,None]+dy,x[:,None]+dx]-d[:,None]
        bg=np.minimum(1.,np.maximum(0.,(delta-.006)/.02))
        a=(bg*dx).sum(1);b=(bg*dy).sum(1)
        norm=np.hypot(a,b).clip(min=.001)
        n=np.column_stack([a/norm,b/norm]).astype('f')
        # Move half a supersampled pixel from interior to silhouette.
        u=np.column_stack([(x+.5)/s-.5,(y+.5)/s-.5])+n*(.4/s)
        return xyz,u.astype('f'),n,xyz[:,2]>.366
    def gradients(self,x,j):
        im=np.log1p(x.astype('f').mean(2))
        g=cv2.GaussianBlur(im,(3,3),.66)
        ux=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3)
        uy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
        mag=ux*ux+uy*uy
        rms=cv2.boxFilter(mag,-1,(11,11))
        weight=self.valid[j]/(mag+.72*rms+.06)
        return np.stack([weight*ux*ux,2.*weight*ux*uy,weight*uy*uy,self.valid[j]],axis=2)
    def match(self,j,T,anchor,rgb,offsets,exact=True):
        shape=self.contour(j,T,anchor)
        if shape is None:return None
        xyz,uv,n,top=shape
        f=self.gradients(rgb,j)
        if exact:
            u=self.pixels(j,T,xyz)
            pix=self.pixels(j,T,xyz[None,:,:]+np.pad(offsets,((0,0),(0,1)))[:,None,:]*.001)
            pts=uv+(pix[:,:,:2]-u[None,:,:2])
        else:
            p=self.pixels(j,T,xyz)[:,:2]
            grad=np.stack([self.pixels(j,T,xyz+np.eye(3)[k]*.001)[:,:2]-p for k in [0,1]])
            pts=uv+(offsets@grad.reshape(2,-1)).reshape(len(offsets),-1,2)
        a=cv2.remap(f,np.ascontiguousarray(pts.astype('f')),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        fit=a[:,:,0]*n[:,0]**2+a[:,:,1]*n[:,0]*n[:,1]+a[:,:,2]*n[:,1]**2
        valid=a[:,:,3]
        values=[]
        for mask in (np.ones(len(xyz),bool),top,~top):
            count=valid[:,mask].sum(1)
            value=fit[:,mask].sum(1)/(count+.025*mask.sum()+1.)
            values.append((value,count))
        return values,(xyz,uv,n,top)
