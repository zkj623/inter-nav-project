"""Geometry transformations used in perception. Units meters unless stated in variable name."""
from pathlib import Path
import numpy as np
import cv2,json
from dual_ik import PairIK
class Rig:
    def __init__(self,assets):
        assets=Path(assets)
        with np.load(assets/'rig.npz',allow_pickle=False)as a:
            for k in ['eye','K','D','origin','xyz','tris']:setattr(self,k,a[k])
        self.ik=PairIK(json.loads((assets/'arms.json').read_text()))
        self.select=[np.flatnonzero((self.xyz[:,1]*i>.12)&(self.xyz[:,2]>.333))for i in (1,-1)]
    def pose(self,actual):
        tcp=self.ik.forward(np.asarray(actual[:14]).reshape(1,2,7))[0][0]
        tcp[:,2,3]+=.0404
        return tcp,tcp@self.eye
    def pixels(self,j,T,v):
        # Camera axes in USD convention. Letterboxed wrist view corresponds to 640 x 528 pixels.
        vec=(v-T[:3,3])@T[:3,:3]
        d=-vec[...,2];x=vec[...,0]/d.clip(min=.01);y=-vec[...,1]/d.clip(min=.01)
        r2=np.clip(x*x+y*y,0,2.6);k=self.D[j];fx,fy,cx,cy=self.K[j]
        rad=1+r2*(k[0]+r2*(k[1]+r2*k[4]))
        xx=x*rad+2*k[2]*x*y+k[3]*(r2+2*x*x)
        yy=y*rad+2*k[3]*x*y+k[2]*(r2+2*y*y)
        u=(fx*xx+cx+.5)*.35-.5;w=(fy*yy+cy+.5)*185./528.+18.5
        return np.stack([u,w,d],-1)
