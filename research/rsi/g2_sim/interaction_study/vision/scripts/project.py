"""Supervision only. Z-buffer visibility from measured joint states and object pose.
All rig intrinsics are from the ACT data recorder. No running policy imports this module.
"""
from vcommon import *
import cv2,ctypes
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(TR))
from g2_kinematics import Kinematics
def makeT(pos,quat):
    a=np.eye(4)
    a[:3,:3]=Rotation.from_quat(np.roll(np.asarray(quat),-1)).as_matrix()
    a[:3,3]=pos
    return a
def initialize():
    global kin,segments,faces,classes,rig,paint
    kin=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    rig={}
    first=Path(read(C/'records/datasets/wb19c/manifest.json')[0]['trial'])
    cfg=read(TR/'official_wrist_config.json')['cameras']
    for i,name in enumerate(cams):
        r=read(first/(name+'_camera_probe.json'))['spec']
        dist=np.zeros(5)
        if i:
            w=cfg['l' if i==1 else 'r']
            dist=np.array([w[k][0]for k in ('k1','k2','p1','p2','k3')])
        rig[name]=(r,makeT(r['xyz'],r['wxyz']),dist)
    segments=[];faces=[];classes=[];offset=0
    for path in sorted((V/'assets/projection').glob('*.npz')):
        if path.stem not in kin.links+['basket_woven']:continue
        z=np.load(path);v=z['vertices'];t=z['faces']
        if not len(v)or not len(t):continue
        segments.append((path.stem,v))
        faces.append(t+offset);offset+=len(v)
        classes.extend([1 if path.stem=='basket_woven'else 2]*len(t))
    faces=np.array(np.vstack(faces),dtype=np.int32,order='C');classes=np.asarray(classes,dtype=np.int32)
    assert 1 in classes and 2 in classes
    paint=ctypes.CDLL(str(V/'assets/raster.so')).paint
    P=ctypes.c_void_p
    I=ctypes.c_int
    paint.argtypes=[P,P,I,P,P,P,I,I];paint.restype=None
def render(q,pose,z=.04,check=None):
    t=np.eye(4);t[2,3]=z
    fk=kin.fk(q,t)
    fk['basket_woven']=makeT(pose[:3],pose[3:])
    xyz=np.vstack([v@fk[n][:3,:3].T+fk[n][:3,3]for n,v in segments]).astype('f')
    group=np.zeros((3,224,224),np.uint8)
    for i,key in enumerate(cams):
        c,extr,k=rig[key];u=fk[c['parent']]@extr
        if check:
            m=read(check/(key+'_camera_probe.json'))
            true=makeT(m['position'],m['quaternion'])
            print('max FK camera discrepancy',key,np.abs(u-true).max())
        vec=(xyz-u[:3,3].astype('f'))@u[:3,:3].astype('f')
        d=-vec[:,2];xx=vec[:,0]/d.clip(min=.01);yy=-vec[:,1]/d.clip(min=.01)
        if i:
            r2=xx**2+yy**2
            # Interpolate distortion only to the valid radius. Extrapolated polynomial roots can fold off-screen geometry back into a camera.
            r2=np.minimum(r2,2.6)
            radial=1.+k[0]*r2+k[1]*r2**2+k[4]*r2**3
            xx,yy=xx*radial+2*k[2]*xx*yy+k[3]*(r2+2*xx**2),yy*radial+2*k[3]*xx*yy+k[2]*(r2+2*yy**2)
        lo,hi=limits[i]
        uv=np.column_stack(((xx*c['fx']+c['cx'])*.35,(yy*c['fy']+c['cy'])*(hi-lo)/(528 if i else 400)+lo,d)).astype('f',order='C')
        valid=np.isfinite(uv).all(1)&(np.abs(uv[:,:2]).max(1)<10000)
        uv[~valid,2]=0
        depth=np.zeros((224,224),np.float32)
        paint(uv.ctypes.data,faces.ctypes.data,len(faces),classes.ctypes.data,depth.ctypes.data,group[i].ctypes.data,224,224)
        group[i,:lo]=0;group[i,hi:]=0
    return group
def process(i):
    from time import time
    start=time()
    f=V/'cache'/('demo%03d.npz'%i)
    dest=f.with_name('label%03d.npy'%i)
    if dest.is_file():return
    with np.load(f)as z:
        q=json.loads(z['start'].item());names=z['joints'].tolist()
        mask=[]
        for a,pose in zip(z['qpos'][z['indices']],z['objects']):
            q.update(dict(zip(names,a)))
            mask.append(render(q,pose))
        mask=np.array(mask)
    assert mask.shape[0]>50 and (mask[0,0]==1).sum()>1000
    temp=dest.with_suffix('.part.npy');np.save(temp,mask);temp.rename(dest)
    print('LABELS',i,len(mask),int((mask==1).sum()),round(time()-start,1),flush=True)
def check():
    from time import time
    z=np.load(V/'cache/demo000.npz')
    q=json.loads(z['start'].item());names=z['joints'].tolist()
    imgs=z['images'];poses=z['objects']
    a=z['qpos'];ix=z['indices'];t=time()
    for j in (0,10,30,49,65,88,100,113,120,150,200,226):
        q.update(dict(zip(names,a[ix[j]])))
        path=Path(read(C/'records/datasets/wb19c/manifest.json')[0]['trial'])if j==0 else None
        mask=render(q,poses[j],check=path)
        items=[]
        for k,u in enumerate(mask):
            rgb=imgs[j,k].astype(float)
            fg=(u==1)
            # Compare against basket color and edge activity; no raw pixels exported.
            if fg.any():
                y,x=np.where(fg);p=rgb[:,:,0]-rgb[:,:,2]
                line=(fg^(cv2.erode(fg.astype('u1'),np.ones((3,3),'u1'))>0))
                edge=cv2.magnitude(*[cv2.Sobel(rgb.mean(2).astype('f'),cv2.CV_32F,1-l,l) for l in range(2)])
                items.append((int(fg.sum()),int(x.mean()),int(y.mean()),round(p[fg].mean()),round(edge[line].mean())))
            else:items.append(None)
        print(ix[j],items)
    print('seconds',time()-t)
if __name__=='__main__':
    initialize()
    if len(sys.argv)<2:check()
    else:
        import multiprocessing as mp
        cv2.setNumThreads(1)
        num=int(sys.argv[1])
        with mp.get_context('fork').Pool(num) as pool:
            list(pool.imap_unordered(process,range(67)))
