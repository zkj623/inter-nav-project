from vcommon import *
import h5py
from concurrent.futures import ProcessPoolExecutor
manifest=C/'records/datasets/wb19c/manifest.json'
def build(pair):
 i,row=pair
 path=V/'cache'/('demo%03d.npz'%i)
 if path.exists():
  with np.load(path)as f:assert f['id'].item()==row['id']
  return
 assert row['asset']=='basket_woven'
 raw=Path(row['trial'])
 with h5py.File(row['cache'],'r') as f:
  n=len(f['qpos'])
  # Downsample on the policy decision grid. The retained label chunks have native resolution.
  ix=np.arange(0,n-1,5)
  images=np.stack([f[k][ix]for k in cams],axis=1)
  q=f['qpos'][:]
  act=f['action'][:]
  ph=f['phase'].asstr()[:]
  assert np.isfinite(q).all() and np.isfinite(act).all()
  assert images.shape==(len(ix),3,224,224,3)
 with h5py.File(raw/'episode.hdf5','r')as f:
  ts=f['timestamps'][ix];names=json.loads(f.attrs['joint_names'])
  assert len(names)==16
 samples=read(raw/'samples.json')
 grid=np.array([t['t']for t in samples])
 nearest=np.abs(ts[:,None]-grid).argmin(axis=1)
 assert np.max(abs(ts-grid[nearest]))<.051
 assert np.max(abs(q[ix]-np.array([[samples[k]['joint_positions'][name]for name in names]for k in nearest])))<.2
 obj=np.array([samples[k]['object_position']+samples[k]['object_quaternion']for k in nearest])
 rest=samples[nearest[0]]['joint_positions']
 tmp=path.with_suffix('.part.npz')
 np.savez(tmp,id=row['id'],split=row['split'],indices=ix,images=images,objects=obj,qpos=q,action=act,phases=np.array(ph,dtype=str),start=json.dumps(rest),joints=np.array(names))
 tmp.replace(path)
 print('CACHED',i,len(ix),path.stat().st_size,flush=True)
if __name__=='__main__':
 dataset=read(manifest)
 assert len(dataset)==67 and len({t['id']for t in dataset})==len(dataset)
 assert len([q for q in dataset if q['split']=='train'])==64
 assert sha(manifest)==sha(X/'runs/wb19c/manifest.json')or read(manifest)==read(X/'runs/wb19c/manifest.json')
 with ProcessPoolExecutor(max_workers=3)as pool:
  list(pool.map(build,enumerate(dataset)))
 save(V/'cache/demos.json',dict(manifest=sha(manifest),rows=[dict(idx=i,source=q['id'],split=q['split'],frames=q['frames'])for i,q in enumerate(dataset)]))
 print('COMPLETE')
