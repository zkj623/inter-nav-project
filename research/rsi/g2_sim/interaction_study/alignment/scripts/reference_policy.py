"""Replay a fixed recorded ACT trajectory, without invoking ACT. Diagnostic only."""
import json,hashlib
from pathlib import Path
import numpy as np
from xy_cam import Recorder as Recording

class Recorder(Recording):
    def configure_policy(self,url,asset,checkpoint,execute=10):
        self.ref=np.load(checkpoint,allow_pickle=False)
        self.ref_sha=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        assert asset=='basket_woven' and self.ref.shape==(1600,16) and np.isfinite(self.ref).all()
        self.action_queue=[]
        self.clipped=0
        self.lastcommand=None
    def command(self,target,phase,robot,world):
        before=self.count
        held=super().command(target,phase,robot,world)
        if self.count==before:return held
        i=self.count-1
        q=np.asarray(robot.get_joint_positions())[[robot.dof_names.index(n) for n in self.names]]
        if not self.action_queue:self.action_queue=list(self.ref[i:i+10])
        desired=self.action_queue.pop(0)
        lim=np.array([[self.kinematics.by_name[n]['lower'],self.kinematics.by_name[n]['upper'],
                       self.kinematics.by_name[n]['velocity']]for n in self.names])
        last=q if self.lastcommand is None else self.lastcommand
        v=np.clip(desired,lim[:,0],lim[:,1])
        v=np.clip(v,last-lim[:,2]/20.,last+lim[:,2]/20.)
        self.clipped+=int(np.count_nonzero(abs(v-desired)>1.e-6))
        self.lastcommand=v
        self.held.update(dict(zip(self.names,map(float,v))))
        self.file['action'][i]=v
        return self.held.copy()
    def finish(self,result):
        result['open_loop_evaluation']=dict(reference_sha256=self.ref_sha,frames=self.count,clipped=self.clipped,
          inference_calls=0,source='station_nominal_90_v1/episode.partial.hdf5 action dataset only; no live image policy')
        super().finish(result)
