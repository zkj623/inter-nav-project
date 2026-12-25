"""Compact demonstration data and approximate, projected segmentation supervision."""
from vcommon import *
import cv2,time
cv2.setNumThreads(1)
def build():
 root=V/'cache';dst=V/'assets/demos'
 dst.mkdir()
 meta=read(root/'demos.json')
 assert meta['manifest']==sha(C/'records/datasets/wb19c/manifest.json')
 total=sum((row['frames']-2)//5+1 for row in meta['rows'])
 def new(k,shape,typ='f4'):
  return np.lib.format.open_memmap(dst/f'{k}.npy',mode='w+',shape=(total,*shape),dtype=typ)
 images=new('rgb',(3,224,224,3),'u1')
 masks=new('seg',(3,112,112),'u1')
 joints=new('q',(16,)); actions=new('chunks',(50,16)); valid=new('valid',(50,),'u1')
 scene=new('source',(),'i4'); phase=new('phase',(),'u1'); train=new('train',(),'u1')
 pos=0;checksum=[]
 for row in meta['rows']:
  i=row['idx'];z=root/f'demo{i:03d}.npz';lab=root/f'label{i:03d}.npy'
  for _ in range(600):
   if lab.exists():break
   time.sleep(2)
  data=np.load(z);idx=data['indices'];a=pos;b=a+len(idx)
  assert data['id']==row['source'] and data['split']==row['split']
  labels=np.load(lab)
  assert len(idx)==len(labels)
  images[a:b]=data['images']
  masks[a:b]=labels[:,:,1::2,1::2]
  joints[a:b]=data['qpos'][idx]
  j=idx[:,None]+np.arange(50);valid[a:b]=j<len(data['action'])
  actions[a:b]=data['action'][np.minimum(j,len(data['action'])-1)]
  scene[a:b]=i
  ph=data['phases'][idx];phase[a:b]=np.select([ph=='common_approach',ph=='approach',ph=='lift',ph=='hold'],[0,1,3,4],2)
  train[a:b]=int(row['split']=='train')
  checksum.append(dict(idx=i,split=row['split'],n=len(labels),source=row['source'],mask_sha=sha(lab)))
  data.close();pos=b
  if i%10==0:print('packed',i,b,flush=True)
 assert pos==total
 for d in [images,masks,joints,actions,valid,scene,phase,train]:d.flush()
 print('frames',total,int(train.sum()),int((1-train).sum()),flush=True)
 save(dst/'ready.json',dict(data_sha=meta['manifest'],labels=checksum,n=total,source=sha(Path(__file__)),geometry=sha(V/'scripts/project.py')))
if __name__=='__main__':build()
