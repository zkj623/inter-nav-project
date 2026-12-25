"""A bounded, observation-driven remedy for a pre-contact fixed point.
No time index or scene identity. The visual posterior and its prior stay unchanged.
"""
import numpy as np
class Preview:
    def __init__(self):
        self.q=None;self.location=None;self.blend=0.
    def measure(self,actual,forecast,offset):
        assert actual.shape==(16,) and forecast.shape==(96,)
        loc=float(forecast@np.arange(96,dtype=float))
        # The gate can only intervene when a spatial residual is already applied and the grippers stay open.
        motion=float(np.mean((actual[:14]-self.q[:14])**2)**.5) if self.q is not None else 0.
        progress=loc-self.location if self.location is not None else 0.
        enabled=bool(self.location is not None and offset.locked and offset.info.get('valid') and
                     np.linalg.norm(offset.delta)>.003 and np.max(actual[14:])<-.68)
        low=bool(enabled and motion<.004 and progress<.25)
        if not enabled:self.blend=0.
        elif low:self.blend=min(1.,self.blend+.5)
        else:self.blend=max(0.,self.blend-.25)
        self.q=actual.copy();self.location=loc
        return dict(motion=motion,progress=progress,forecast=loc,low=low,enabled=enabled,blend=self.blend)
