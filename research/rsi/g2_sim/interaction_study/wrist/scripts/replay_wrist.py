"""Verify exact online sensor order, independent CPU policy and post-limit actuator targets."""
from vcommon import *
import cv2,torch,h5py,time
from audit_vision import frame
sys.path.insert(0,str(V/'deploy'))
from cpu_app import build
sys.path.insert(0,str(TR))
from g2_kinematics import Kinematics
def verify(job,actor,kin,out):
    t=read(job/'summary.json');sub=job/'trials'/t['trial']
    trace=[json.loads(v)for v in (job/'vision_trace.jsonl').read_text().splitlines()]
    method=t['vision_mode'].rsplit('_',1)[0]
    actor.reset();cmd=[];history=[];images=[];trims=[];delta=[];t0=time.time()
    with h5py.File(sub/'episode.partial.hdf5')as f:
        ix=np.flatnonzero(f['rgb_present'][:])
        names=json.loads(f.attrs['joint_names']);q=f['observations/qpos'][:][ix];truth=f['action'][:]
        assert names==read(V/'deploy/joint_names.json')
        lim=np.array([[kin.by_name[n][key]for key in ('lower','upper','velocity')]for n in names])
        assert len(trace)==len(ix) and np.array_equal(ix,np.arange(len(ix))*10)
        prev=q[0]
        for j,k in enumerate(ix):
            x=frame(f,k)
            assert hashlib.sha256(x.tobytes()).hexdigest()==trace[j]['rgb']
            block,info=actor.predict(x,q[j])
            assert np.isfinite(block).all()and block.shape==(50,16)
            if method in ('servo','once','guard','once2','servo2'):
                w=info['wrist'];z=trace[j]['registration']['wrist']
                trims.append(abs(z['adjustment_mm']-w['adjustment_mm']))
                if z['used']!=w['used']or z['frozen']!=w['frozen']:delta.append(j)
                if method in ('servo','guard'):images.append(x)
            for a in block[:10]:
                val=np.clip(a,lim[:,0],lim[:,1])
                prev=np.clip(val,prev-lim[:,2]/20.,prev+lim[:,2]/20.)
                cmd.append(prev)
    gap=abs(np.array(cmd)[:len(truth)]-truth)
    if images:
        folder=V/'eval/sensors';folder.mkdir(exist_ok=True)
        p=folder/(job.name+'.npz')
        if not p.exists():np.savez_compressed(p,rgb=np.stack(images),qpos=q)
    rec=dict(job=job.name,mode=t['vision_mode'],calls=len(ix),score_sha=sha(job/'summary.json'),max_rad=float(gap.max()),
             mae_rad=float(gap.mean()),p99_rad=float(np.quantile(gap,.99)),trim_gap_mm=max(trims)if trims else None,
             differing_gate_calls=delta,elapsed_s=time.time()-t0,code=sha(Path(__file__)))
    save(out,rec);print(job.name,'calls',len(ix),'max',rec['max_rad'],'trim gap',rec['trim_gap_mm'],'changed',delta,flush=True)
def main():
    cv2.setNumThreads(1);torch.set_num_threads(3)
    kin=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    folder=V/'eval/cpu';folder.mkdir(exist_ok=True)
    files=sorted((V/'runs').glob('*/audit.json'))
    for method in (sys.argv[1].split(',')if len(sys.argv)>1 else ('prior','base','once','servo','bound','guard','once2','servo2')):
        actor=None
        for f in files:
            job=f.parent
            if not read(f)['mode'].startswith(method+'_'):continue
            out=folder/(job.name+'.json')
            if out.exists():continue
            if actor is None:actor=build(method.removesuffix('2'))
            verify(job,actor,kin,out)
        del actor
if __name__=='__main__':main()
