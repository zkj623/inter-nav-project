"""Pre-close lateral visual alignment, activated by measured pose and image quality.
No scene ID, placement list, contact state, simulation clock or object truth enters this file.
"""
from collections import deque
from pathlib import Path
import numpy as np
from binocular import Binocular
from position_feedback import Position,ramps

class WristPosition(Position):
    def __init__(self,base,assets,variant='servo'):
        assert variant in ('once','servo')
        self.variant=variant
        super().__init__(base)
        self.rig=Binocular(assets)
    def reset(self):
        super().reset()
        self.window=deque(maxlen=5)
        self.seen=0
        self.closed=False
        self.active=False
        self.adjustment=0.
        self.latch=None
        self.proposal=0.
        self.obslog=None
    @staticmethod
    def quality(result):
        if result is None:return 'insufficient_contour'
        if result['clipped']:return 'outside_grid'
        for label in ('left','right'):
            v=result[label]
            if v['support']<110 or v['peak']<.115:return 'weak_'+label
        if result['peak']<.15 or result['gap']<.012:return 'low_margin'
        if abs(result['left']['y']-result['right']['y'])>6.:return 'disagree'
        return 'accepted'
    def update_wrist(self,rgb,actual):
        assert rgb.shape==(2,224,224,3)and actual.shape==(16,)
        self.proposal=self.adjustment
        pos=self.rig.pose(actual)[0][:,:3,3]
        height=pos[:,2].mean();width=pos[0,1]-pos[1,1]
        measured=1000.*pos[:,1].mean()
        self.obslog=dict(reason='not_in_view',observation=None,delta_before=self.adjustment,
                height_m=float(height),width_m=float(width),mid_y_mm=float(measured),grip_max=float(actual[14:].max()),
                used=False,y_median_mm=None,error_mm=None,goal_mm=None)
        if self.closed or actual[14:].max()>-.72 or (self.active and height<.439):
            self.closed=True;self.obslog['reason']='held_before_close';return
        if not(self.locked and self.info.get('valid')and np.linalg.norm(self.delta)>.003):
            self.obslog['reason']='no_head_anchor';return
        if not (.439<=height<=.518 and .365<=width<=.588):return
        self.active=True
        anchor=1000.*self.delta
        if self.variant=='once' and self.latch is not None:
            self.obslog['reason']='latched'
        else:
            r=self.rig.register(rgb,actual,anchor)
            reason=self.quality(r)
            self.obslog.update(observation=r,reason=reason)
            if reason!='accepted':return
            self.window.append(float(r['estimate'][1]));self.seen+=1
            yy=float(np.median(self.window))
            if len(self.window)<4 or np.median(abs(np.asarray(self.window)-yy))>1.4:
                self.obslog['reason']='stabilizing';return
            if self.variant=='once':self.latch=yy
        goal=self.latch if self.variant=='once'else float(np.median(self.window))
        innovation=goal-anchor[1]-self.adjustment
        error=goal-measured
        if self.variant=='once':
            requested=innovation
        else:
            # A translation of both TCPs preserves their spacing. Servo the measured center,
            # with weak damping toward the observed basket position to limit drift.
            requested=.62*error+.25*innovation
            if abs(error)<.4:requested=0.
        # The wrist residual is additional to the coarse head registration.
        wanted=np.clip(self.adjustment+requested,goal-anchor[1]-3.5,goal-anchor[1]+3.5)
        limited=np.clip(wanted,-14.,14.)
        limited=np.clip(limited,-26.-anchor[1],26.-anchor[1])
        step=np.clip(limited-self.adjustment,-2.4,2.4)
        self.proposal=float(self.adjustment+step)
        self.obslog.update(used=True,y_median_mm=goal,error_mm=float(error),goal_mm=float(goal-anchor[1]))
    def command(self,act):
        assert act.shape==(50,16)and self.obslog is not None
        if act[:10,14:].max()>-.72:
            self.closed=True
            self.proposal=self.adjustment
            self.obslog.update(used=False,reason='closure_command')
        if self.closed:assert abs(self.proposal-self.adjustment)<1.e-10
        u=ramps(np.mean((act[:,:14]-self.start[:14])**2,axis=1)**.5,.13,.72)
        shift=u[:,None]*np.r_[self.delta,0.]
        # Interpolate the commanded trim within a block. Only the first ten steps are executed.
        blend=ramps(np.arange(1,51,dtype=float)/10.,0.,1.)
        trim=self.adjustment+blend*(self.proposal-self.adjustment)
        shift[:,1]+=trim*.001
        if np.max(abs(shift))<1.e-7:
            out=act.copy();e=np.zeros((50,2));rot=e
        else:out,e,rot=self.ik.solve(act,shift)
        self.prev=out[9]-act[9]
        self.adjustment=self.proposal
        assert np.isfinite(out).all()and abs(self.adjustment)<=14.001 and abs(self.prev).max()<.65
        assert np.array_equal(out[:,14:],act[:,14:])
        self.obslog.update(frozen=bool(self.closed),adjustment_mm=self.adjustment,accepted=self.seen,
                head_y_mm=float(self.delta[1]*1000.),policy=self.variant)
        log=dict(last=self.info,locked=bool(self.locked),observations=len(self.obs),estimate_mm=self.pose.tolist(),
            residual_mm=(self.delta*1000.).tolist(),sent_mm=(shift[9]*1000.).tolist(),max_ik_mm=float(e[:10].max()*1000.),
            max_angle_rad=float(rot[:10].max()),max_change_rad=float(abs(self.prev).max()),wrist=self.obslog)
        return out,log
