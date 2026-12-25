"""Symmetric grasp-width guard for a known upright basket. Do not modify actuator gripper targets.
This is a command-space bound during closure. Only the preceding open-jaw servo updates from images.
"""
import numpy as np,json
from pathlib import Path
from position_feedback import Position
from wrist_servo import WristPosition

class SpanMixin:
    def reset(self):
        super().reset()
        self.opened_wide=False
        self.span_enabled=False
        self.last_per_arm=0.
    def set_limit(self,assets):
        self.width_mm=float(json.loads((Path(assets)/'spacing.json').read_text())['floor_mm'])
        assert 390.<=self.width_mm<=400.
    def check_width(self,q):
        tips=self.ik.forward(q[:14].reshape(1,2,7))[0][0,:,:3,3]
        width=tips[0,1]-tips[1,1]
        height=tips[:,2].mean()+.0404
        if height<.55 and width>.38:self.opened_wide=True
        self.precondition=bool(self.opened_wide and height<.455 and width>.365)
        self.actual_span_mm=1000.*float(width)
        self.height_m=float(height)
        self.opening=float(q[14:].max())
    def command(self,act):
        out,log=super().command(act)
        if self.precondition and max(self.opening,float(act[:10,14:].max()))>-.72:
            self.span_enabled=True
        old=self.ik.forward(out[:,:14].reshape(-1,2,7))[0][:,:,:3,3]
        separation=old[:,0,1]-old[:,1,1]
        desired=np.zeros(len(act))
        if self.span_enabled:
            desired=np.clip((.001*self.width_mm-separation)*.5,0.,.006)
        # Clamp the change in the additional displacement even if the ACT block boundary is discontinuous.
        path=[]
        carry=self.last_per_arm
        for target in desired:
            carry=float(np.clip(target,carry-.0004,carry+.0004))
            path.append(carry)
        per=np.array(path)
        d=np.column_stack([np.zeros(len(act)),per,np.zeros(len(act))])
        changed=out.copy()
        if np.max(per)>1.e-9:
            # The two 7-DoF chains are independent. Solve opposite translations with fixed orientations.
            plus,pe,pr=self.ik.solve(out,d)
            minus,me,mr=self.ik.solve(out,-d)
            changed[:,:7]=plus[:,:7];changed[:,7:14]=minus[:,7:14]
            log['max_ik_mm']=max(log['max_ik_mm'],float(pe[:10,0].max()*1000.),float(me[:10,1].max()*1000.))
            log['max_angle_rad']=max(log['max_angle_rad'],float(pr[:10,0].max()),float(mr[:10,1].max()))
        new=self.ik.forward(changed[:,:14].reshape(-1,2,7))[0][:,:,:3,3]
        width=new[:,0,1]-new[:,1,1]
        dc=(new-old).mean(1)
        growth=np.diff(np.r_[self.last_per_arm,per[:10]])
        self.prev=changed[9]-act[9]
        self.last_per_arm=float(per[9])
        log['max_change_rad']=float(abs(self.prev).max())
        log['span']=dict(armed=self.span_enabled,actual_mm=self.actual_span_mm,
                 min_command_before_mm=float(1000.*separation[:10].min()),min_command_after_mm=float(1000.*width[:10].min()),
                 max_extra_mm=float(1000.*np.max(per[:10])),end_mm=float(1000.*per[9]),
                 rate_max_mm=float(1000.*np.max(abs(growth))),peak_center_change_mm=float(1000.*np.max(np.linalg.norm(dc[:10],axis=1))),
                 goal_mm=self.width_mm,height_m=self.height_m)
        assert np.array_equal(changed[:,14:],act[:,14:]) and np.max(abs(growth))<.000401 and np.all(np.isfinite(changed))
        assert np.max(abs(self.prev))<.66 and np.max(per)<=.006001
        return changed,log
class SpanHead(SpanMixin,Position):
    pass
class SpanWrist(SpanMixin,WristPosition):
    pass
def make_offset(policies,assets,variant):
    if variant=='bound':operator=SpanHead(policies)
    elif variant=='guard':operator=SpanWrist(policies,assets,'servo')
    else:raise ValueError('unknown treatment')
    operator.set_limit(assets)
    return operator
