"""Local camera registration and constrained residual in the two end-effector frames.
No frame ID, simulator state, task, sequence length, contact feedback or external plan is read.
"""
from pathlib import Path
import numpy as np,json,cv2
from dual_ik import PairIK
from pose2d import Finder

def ramps(v,a,b):
    p=np.clip((v-a)/(b-a),0.,1.)
    return p*p*(3.-2.*p)
class Position:
    def __init__(self,base):
        base=Path(base)
        cv2.setNumThreads(1)
        self.finder=Finder(base/'grid.npz')
        self.ik=PairIK(json.loads((base/'arms.json').read_text()))
        self.reset()
    def reset(self):
        self.start=None;self.prev=np.zeros(16)
        self.obs=[];self.locked=False
        self.delta=np.zeros(2)
        self.pose=np.zeros(2)
        self.info={}
    def correct_state(self,q):
        if self.start is None:self.start=q.copy()
        return q-self.prev
    def seeing(self,q):
        # Stop updating before the grippers occlude the rim. Keep the selected shift through contact.
        if np.mean((q[:14]-self.start[:14])**2)**.5>.105:self.locked=True
        return not self.locked
    def observe(self,image,prob):
        values=self.finder.scores(image,prob)
        dark=np.mean(image[122:159,91:139])<26.
        mx,peak,gap,iou=self.finder.estimate(values,(.35,1.,.25)if dark else(0.,0.,1.))
        # Quantization and projected edge offsets, estimated from auxiliary-domain camera checks.
        bias=np.array([10.,4.])if dark else np.array([2.,2.])
        xy=mx-bias
        self.obs.append([float(xy[0]),float(xy[1]),gap,peak])
        v=np.array(self.obs[-7:])
        self.pose=np.median(v[:,:2],axis=0)
        dispersion=np.median(np.linalg.norm(v[:,:2]-self.pose,axis=1))
        valid=(np.median(v[:,2])>=.012 and dispersion<12. and np.median(v[:,3])>.32)
        # Smooth dead zone near nominal. Limit residuals even when registration fails.
        correction=self.pose*ramps(np.linalg.norm(self.pose),16.,28.) if valid else np.zeros(2)
        correction=np.clip(correction,[-50.,-26.],[50.,26.])
        self.delta=correction*1.e-3
        self.info=dict(x_mm=float(xy[0]),y_mm=float(xy[1]),dark=bool(dark),score=peak,
                gap=gap,mask_agreement=iou,dispersion_mm=float(dispersion),valid=bool(valid))
    def command(self,act):
        assert act.shape==(50,16)
        # Use the ACT posture to smoothly turn on geometric correction before closure.
        u=ramps(np.mean((act[:,:14]-self.start[:14])**2,axis=1)**.5,.13,.72)
        shift=u[:,None]*np.r_[self.delta,0.]
        if np.max(np.abs(shift))<=1.e-7:
            out=act.copy();e=np.zeros((50,2));r=e
        else:
            out,e,r=self.ik.solve(act,shift)
        self.prev=out[9]-act[9]  # only first 10 of the 50-step ACT block are issued
        audit=dict(last=self.info,locked=bool(self.locked),observations=len(self.obs),estimate_mm=self.pose.tolist(),
                   residual_mm=(1000.*self.delta).tolist(),sent_mm=(1000.*shift[9]).tolist(),
                   max_ik_mm=float(1000*e[:10].max()),max_angle_rad=float(r[:10].max()),max_change_rad=float(abs(self.prev).max()))
        assert np.isfinite(out).all() and np.max(np.abs(self.prev))<.65 and np.array_equal(out[:,14:],act[:,14:])
        return out,audit
