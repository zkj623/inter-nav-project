"""Check independent CPU predictions from trial RGBs and qpos, with actual limit enforcement."""
from vcommon import *
import cv2,h5py,torch,time
from audit_vision import frame
S=V/'spatial';A=V/'adjust'
sys.path.insert(0,str(S/'standalone'))
from cross_cpu import CrossTrackACT
sys.path.insert(0,str(TR))
from g2_kinematics import Kinematics
def verify(mode,folder,model,robot):
    records=A/'cross/cpu'
    records.mkdir(parents=True,exist_ok=True)
    dest=records/(folder.name+'.json')
    if dest.exists():return
    rec=read(folder/'summary.json')
    assert rec['vision_mode']==mode and rec['vision_config_sha']==sha(V/'protocol'/(mode+'.json'))
    tr=folder/'trials'/rec['trial']
    model.reset();images=[];q=[];pred=[];poses=[]
    with h5py.File(tr/'episode.partial.hdf5')as h:
        ix=np.flatnonzero(h['rgb_present'][:]);assert np.array_equal(ix,np.arange(len(ix))*10)
        obs=h['observations/qpos'][:][ix]
        actions=h['action'][:]
        assert len(ix)==rec['policy_calls']
        names=json.loads(h.attrs['joint_names'])
        assert names[:14]==model.offset.ik.names
        limits=np.array([[robot.by_name[j][k]for k in ('lower','upper','velocity')]for j in names])
        prev=obs[0];weights=[];gains=[]
        start=time.time()
        for j,i in enumerate(ix):
            rgb=frame(h,i)
            out,info=model.predict(rgb,obs[j]);poses.append(info['estimate_mm']);weights.append(info['preview']['blend']);gains.append(info['preview']['cross_weight'])
            if mode=='track_correct':images.append(rgb)
            for z in out[:10]:
                clipped=np.clip(z,limits[:,0],limits[:,1])
                prev=np.clip(clipped,prev-limits[:,2]/20.,prev+limits[:,2]/20.)
                pred.append(prev)
        elapsed=time.time()-start
    online=np.stack([json.loads(s)['registration']['estimate_mm']for s in (folder/'vision_trace.jsonl').read_text().splitlines()])
    assert online.shape==(len(ix),2)
    gpu_blend=np.array([json.loads(s)['registration']['preview']['blend']for s in (folder/'vision_trace.jsonl').read_text().splitlines()])
    gpu_gain=np.array([json.loads(s)['registration']['preview']['cross_weight']for s in (folder/'vision_trace.jsonl').read_text().splitlines()])
    gain_error=float(np.max(np.abs(np.array(gains)-gpu_gain)))
    mismatch=int(np.count_nonzero(np.asarray(weights)!=gpu_blend))
    gap=np.abs(np.asarray(pred)[:len(actions)]-actions)
    pose_gap=np.max(np.abs(np.asarray(poses)-online))
    summary=dict(job=folder.name,task=read(folder/'request.json')['scenario'],mode=mode,calls=len(ix),elapsed_s=elapsed,
                source=sha(folder/'summary.json'),blend_mismatch=mismatch,max_gain_diff=gain_error,mae_rad=gap.mean(),max_rad=gap.max(),p99_rad=np.quantile(gap,.99),pose_gap_mm=pose_gap)
    print(summary,flush=True)
    if mode=='track_correct':
        path=records/(folder.name+'.npz')
        if not path.exists():
            np.savez_compressed(path,rgb=np.asarray(images),qpos=obs.astype('f4'))
    save(dest,summary)
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1)
    model=CrossTrackACT(S/'standalone',V/'release/Genie02-ACT-CPU')
    robot=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    for mode in ('track_correct','track_nominal'):
        for tid in rooms:
            hits=[d for d in (V/'runs').glob(mode+'_'+tid.lower().replace('-','')+'_*') if (d/'audit.json').is_file()]
            if not hits:continue
            assert len(hits)==1
            verify(mode,hits[0],model,robot)
