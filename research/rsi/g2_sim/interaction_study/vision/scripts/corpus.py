"""Read the actual input to the policy, not the review camera. Labels are for reporting only."""
import os,sys,numpy as np,h5py,cv2
from pathlib import Path
from vcommon import *
def frames(folder):
    paths=list((folder/'trials').rglob('episode.partial.hdf5'))
    assert len(paths)==1,paths
    src=paths[0]
    with h5py.File(src,'r')as f:
        select=np.flatnonzero(f['rgb_present'][:])
        assert np.array_equal(select,np.arange(len(select))*10)
        q=f['observations/qpos'][:][select];a=f['action'][:]
        assert np.isfinite(q).all()
        names=json.loads(f.attrs['joint_names'])
        im=[]
        for cam,(a0,a1) in zip(cams,limits):
            ds=f['observations/images/'+cam]
            y=np.zeros((len(select),224,224,3),np.uint8)
            for i,k in enumerate(select):
                y[i,a0:a1]=cv2.resize(ds[k],(224,a1-a0),interpolation=cv2.INTER_AREA)
            im.append(y)
        # No command data is included in policy images.
        imgs=np.stack(im,axis=1)
        return src,imgs,q,names,f['timestamps'][:][select],a
def package_entry(folder,out,kind,with_mask=True):
    if out.is_file():return
    f,im,q,names,t,act=frames(folder)
    h=read(f.parent/'result.json')
    if 'policy_evaluation'in h:
        assert h['policy_evaluation']['execute_steps']==10
        assert h['policy_evaluation']['sha256']==cksha
    mask=[]
    if with_mask:
        import project
        z=read(f.parent/'samples.json')
        pos=np.array([v['t']for v in z]);ix=abs(t[:,None]-pos[None,:]).argmin(axis=1)
        assert np.max(abs(t-pos[ix]))<.051
        for j,k in enumerate(ix):
            v=z[k]
            state=v['joint_positions'].copy();state.update(dict(zip(names,q[j])))
            mask.append(project.render(state,v['object_position']+v['object_quaternion'],v['base_position'][2])[:,1::2,1::2])
    y=np.zeros((len(q),50,16),'f4')
    for i in range(len(q)):
        y[i]=act[np.minimum(np.arange(i*10,i*10+50),len(act)-1)]
    tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,source=folder.name,split=kind,images=im,q=q,seg=np.array(mask),actions=y,hash=sha(f.parent/'result.json'))
    tmp.replace(out)
    print('READY',folder.name,out.name,len(im),round(float(im.mean()),2),flush=True)
def prepare(tag):
    import project
    project.initialize()
    if tag=='teacher':
        names=[(R/'station_nominal_90_v1','nominal','source_teacher')]
    elif tag=='aux':
        names=[(V/'runs'/('aux_'+a),a,'training_render')for a in ['s02','s06']]
        for f,n,k in names:assert read(f/'ready.json')['training_only']
    elif tag=='test':
        names=[]
        for tid in rooms:
            n=tid[:3].lower()
            # Both are EVAL-ONLY. Teacher is trained exclusively on original clean sRGB.
            names.extend([(R/raw_task(tid),n+'_live','test_live'),
                          (R/('s01open01'if n=='s01'else'extra_'+tid.lower().replace('-','')+'_open'),n+'_open','test_open')])
    else:raise ValueError(tag)
    directory=V/'assets'/tag;directory.mkdir(exist_ok=True)
    for folder,name,kind in names:package_entry(folder,directory/(name+'.npz'),kind)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for flag in sys.argv[1:]:prepare(flag)
