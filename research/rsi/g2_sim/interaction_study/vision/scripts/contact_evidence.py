"""Diagnostic only. Never used in the actor. Align measured states by time, without interpolation."""
from vcommon import *
import h5py
def summarize(job):
    s=read(job/'summary.json')
    f=job/'trials'/s['trial']
    d=read(f/'result.json')
    raw=read(f/'samples.json')
    base=np.load(V/'assets/teacher/nominal.npz')
    with h5py.File(f/'episode.partial.hdf5','r')as h:
        q=h['observations/qpos'][:][::10]
        act=h['action'][:][::10]
        n=len(q)
        teacher=base['actions'][:n,0]
        targets=base['q'][:n]
        x=abs(act[:,:14]-teacher[:,:14]).mean(1)
        y=abs(q[:,:14]-targets[:,:14]).mean(1)
        nearest=np.linalg.norm(q[:,None,:14]-base['q'][None,:,:14],axis=2).argmin(1)
    grouped=np.array([[sum(float(v)for n,v in p['finger_forces'].items() if n.startswith('gripper_'+k+'_'))for k in ('l_inner','l_outer','r_inner','r_outer')]for p in raw])
    contact=(grouped>=.5).sum(axis=1)
    both=((grouped[:,:2]>=.5).any(axis=1)&(grouped[:,2:]>=.5).any(axis=1))
    valid_height=np.array([p['lift_m']>=.15 and p['tilt_deg']<=20 for p in raw])
    ret=dict(job=job.name,n=n,peak_m=s['max_lift_m'],finger_peak=int(contact.max()),both_touch=int(both.sum()),
       four_touch=int((contact==4).sum()),raised_four_touch=int((valid_height&(contact==4)).sum()),samples=len(raw),clipped=d['policy_evaluation']['clipped_values'],terminal_phase=int(nearest[-1]),
       time_error_mae=float(x.mean()),trajectory_mae=float(y.mean()))
    for k in [0,10,25,40,55,65,80,100,120,140,159]:
        if k>=n:continue
        ret['t'+str(k)]=tuple(round(float(v),4)for v in [x[k],y[k],q[k,-2],q[k,-1],nearest[k]])
    return ret
if __name__=='__main__':
    for name in sys.argv[1:]:
        p=V/'runs'/name
        if (p/'summary.json').is_file(): print(json.dumps(summarize(p)))
