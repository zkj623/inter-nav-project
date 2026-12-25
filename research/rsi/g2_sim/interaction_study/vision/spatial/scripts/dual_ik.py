"""Batched position-only residual with full orientation constraint for two 7-DoF chains."""
import numpy as np
from scipy.spatial.transform import Rotation

class PairIK:
    def __init__(self,description):
        arms=[description['arms'][k]for k in ('l','r')]
        self.base=np.asarray([a['mount']for a in arms])
        self.joint=np.asarray([[q['origin'] for q in a['chain']]for a in arms])
        self.axes=np.asarray([[q['axis']for q in a['chain']]for a in arms])
        self.lo=np.asarray([[q['low']for q in a['chain']]for a in arms])
        self.hi=np.asarray([[q['high']for q in a['chain']]for a in arms])
        self.hand=np.asarray([a['last'] for a in arms])@np.asarray(description['tcp'])
        self.names=[q['name']for a in arms for q in a['chain']]
        self.weights=np.array([1.,1.,.7,1.,.7,.8,.16])
    def forward(self,q):
        assert q.ndim==3 and q.shape[1:]==(2,7)
        m=len(q)
        turns=Rotation.from_rotvec((self.axes*q[...,None]).reshape(-1,3)).as_matrix().reshape(m,2,7,3,3)
        H=np.broadcast_to(self.base,(m,2,4,4)).copy()
        centers=[];lines=[]
        for i in range(7):
            H=H@self.joint[:,i]
            centers.append(H[:,:,:3,3].copy())
            lines.append((H[:,:,:3,:3]@self.axes[:,i,:,None])[...,0])
            H[:,:,:3,:3]=H[:,:,:3,:3]@turns[:,:,i]
        tip=H@self.hand
        dz=tip[:,:,:3,3][:,:,None]-np.stack(centers,2)
        omega=np.stack(lines,2)
        J=np.concatenate([np.cross(omega,dz),omega],axis=-1)
        return tip,J.swapaxes(-2,-1)
    def solve(self,proposed,shift):
        # shift is expressed in the robot base frame, same on both hands.
        assert proposed.ndim==2 and proposed.shape[1]==16
        q0=proposed[:,:14].reshape(-1,2,7).astype(float)
        q=q0.copy()
        tf0,_=self.forward(q0)
        goal=tf0[:,:,:3,3]+np.asarray(shift).reshape(-1,1,3)
        def loss(q):
            H,J=self.forward(q)
            o=tf0[:,:,:3,:3]@H[:,:,:3,:3].swapaxes(-2,-1)
            error=Rotation.from_matrix(o.reshape(-1,3,3)).as_rotvec().reshape(len(q),2,3)
            return np.concatenate([goal-H[:,:,:3,3],error],axis=2),J
        for i in range(6):
            e,J=loss(q)
            if np.max(np.abs(e))<.00007:break
            # Damped weighted minimum displacement. Exclude steps pushing through a hard stop.
            w=self.weights*np.ones_like(q)
            for blocked in range(3):
                jt=J.swapaxes(-2,-1)*w[:,:,:,None]
                dq=(jt@np.linalg.solve(J@jt+(.012**2)*np.eye(6),e[...,None]))[...,0]
                unable=((q<=self.lo+1.e-6)&(dq<0))|((q>=self.hi-1.e-6)&(dq>0))
                if not unable.any():break
                w[unable]=0.
            q=np.minimum(self.hi,np.maximum(self.lo,q+np.clip(dq,-.13,.13)))
        error,_=loss(q)
        result=proposed.copy()
        result[:,:14]=q.reshape(-1,14)
        assert np.isfinite(result).all()
        return result,np.linalg.norm(error[:,:,:3],axis=2),np.linalg.norm(error[:,:,3:],axis=2)
