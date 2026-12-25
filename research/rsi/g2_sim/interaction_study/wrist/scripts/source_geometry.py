"""Data-disk camera calibration utilities. No room episodes or scene metadata."""
from vcommon import *
from rim_edges import *
from scipy.spatial.transform import Rotation
import time
P=Path(os.environ['OLDV'])
def demos(ids,indices):
    imgs=np.load(P/'assets/demos/rgb.npy',mmap_mode='r')
    qpos=np.load(P/'assets/demos/q.npy',mmap_mode='r')
    src=np.load(P/'assets/demos/source.npy',mmap_mode='r')
    head=read(P/'assets/demos/ready.json')
    for i in ids:
        p=P/'cache'/('demo%03d.npz'%i)
        with np.load(p,allow_pickle=False)as z:
            split=z['split'].item();rows_=np.flatnonzero(src==i)
            states=z['objects'];assert len(rows_)==len(states)
            assert split==('train'if i<64 else'validation')
            assert np.max(abs(qpos[rows_]-z['qpos'][z['indices']]))<.00001
            for j in indices:
                yield i,j,qpos[rows_[j]].astype('f8'),imgs[rows_[j],1:].copy(),states[j]
def geometry():
    first=next(demos([0],[44]))
    # Initialization uses the repeated near-upright resting geometry of the source basket only.
    obj=first[-1]
    r=Rotation.from_quat(np.roll(obj[3:],-1)).as_matrix()
    f=TR/'object_assets/basket_woven.npz'
    a=np.load(f,allow_pickle=False)
    mesh=np.asarray(a['vertices']@r.T,dtype='f4')
    triangles=np.asarray(a['faces'],dtype='i4')
    sel=(mesh[triangles][:,:,2].max(1)>.25)
    use=np.unique(triangles[sel])
    tri=np.searchsorted(use,triangles[sel]).astype('i4')
    out=V/'assets/rim.npz'
    if not out.exists():np.savez_compressed(out,xyz=mesh[use],tris=tri,z=float(obj[2]))
    print(len(use),len(tri),np.round(obj,6),sha(out),flush=True)
def criterion(model,code,j,T,b,im,shifts):
    s=model.contour(j,T,b)
    if s is None:return None
    xyz,uv,n,top=s
    coords=np.ascontiguousarray(uv[None]+shifts[:,None,:],dtype='f')
    g=model.gradients(im,j)
    a=cv2.remap(g,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    aligned=a[:,:,0]*n[:,0]**2+a[:,:,1]*n[:,0]*n[:,1]+a[:,:,2]*n[:,1]**2
    valid=a[:,:,3]
    records=[]
    for k,mask in [('rim',~top),('loop',top),('both',np.ones(len(top),bool))]:
        if mask.sum()<30:continue
        denom=valid[:,mask].sum(1)
        val=aligned[:,mask].sum(1)/(denom+.025*mask.sum()+1)
        ix=int(np.argmax(val));op=shifts[ix]
        d2=((shifts-op)**2).sum(1);ok=d2<=4.
        weight=np.exp(120*(val[ok]-val[ix]));offset=weight@shifts[ok]/weight.sum()
        peak=val[ix]
        diff=peak-val[d2>=9.].max()
        records.append(dict(geometry=code,region=k,view=j,du=offset[0],dv=offset[1],peak=peak,gap=diff,
                     zero=val[len(val)//2],n=round(float(denom[ix]))))
    return records
def use_rim(model):
    with np.load(V/'assets/rim.npz')as r:
        model.xyz=r['xyz'];model.tris=np.ascontiguousarray(r['tris'].astype('i4'));model.labels=np.ones(len(model.tris),'i4')
        model.origin[2]=float(r['z'])
    return model
def summarize(rows_):
    for name in ['low','cad']:
        for part in ('rim','loop','both'):
            for j in [0,1]:
                a=[x for x in rows_ if x['geometry']==name and x['region']==part and x['view']==j]
                z=np.array([[x[k]for k in ['du','dv','peak','zero','gap']]for x in a])
                print(name,part,j,len(z),np.round(np.median(z,0),3),'q25/75',np.round(np.quantile(z[:,:2],[.25,.75],axis=0).ravel(),2),flush=True)
def main():
    cv2.setNumThreads(1)
    t=time.time()
    geometry()
    systems={'low':Edges(V/'assets'),'cad':use_rim(Edges(V/'assets'))}
    examples=[]
    ids=list(range(0,64,3))
    grids=candidates(6.,1.)
    for i,k,q,im,obj in demos(ids,[32,36,40,44,48,52,56,60,64,68]):
        tcp,eyes=systems['cad'].pose(q)
        for name,net in systems.items():
            xy=1000*(obj[:2]-net.origin[:2])
            for j in (0,1):
                r=criterion(net,name,j,eyes[j],xy,im[j],grids)
                if r:examples.extend([dict(demo=i,index=k,height_mm=1000*tcp[:,2,3].mean(),**d)for d in r])
        if k==68 and i%12==0:print(i,'elapsed',round(time.time()-t,1),flush=True)
    table(V/'eval/pixel_calibration.csv',examples)
    summarize(examples)
if __name__=='__main__':main()
