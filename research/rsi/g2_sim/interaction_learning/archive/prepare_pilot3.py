from pathlib import Path
import json,hashlib,cv2,h5py,numpy as np,collections
W=Path('/data20t/embodied/zkj/inter-nav-results/g2-policy-overnight-20261124'); R=W.parent/'g2-act-threecam-20261124'; D=W/'datasets/pilot3_expanded_correction'; D.mkdir(parents=True,exist_ok=True); (D/'cache').mkdir(exist_ok=True)
# select expanded three-camera caches already converted by prior audited dataset builders
rows=[]
def add_manifest(path,asset,max_train=14,max_val=1,regimes=None):
 data=json.loads(Path(path).read_text()); cand=[r for r in data if r.get('asset')==asset]
 if regimes: cand=[r for r in cand if r.get('regime') in regimes]
 train=[r for r in cand if r.get('split')=='train'][:max_train]; val=[r for r in cand if r.get('split')=='validation'][:max_val]
 for r in train+val:
  if not Path(r['cache']).exists(): continue
  rows.append(dict(asset=asset,id=r.get('id'),task_id=0,pose_group=r.get('pose_group',r.get('id')),split='validation' if r in val else 'train',cache=r['cache'],source=r.get('source'),trial=r.get('trial'),frames=int(r['frames']),xy_yaw=r.get('xy_yaw',[0,0,0]),regime=r.get('regime','expanded')))
add_manifest(R/'basket_woven_genwide_act_20261215/datasets/woven_genwide_v1/manifest.json','basket_woven',14,1,['w','mid','far','xfar'])
add_manifest(R/'bin_pedal_genwide_act_20261216/datasets/pedal_genwide_v1/manifest.json','bin_pedal',14,1,['w','mid','far','xfar'])
add_manifest(R/'joint_basket_suitcasewide_20261212/datasets/joint_v1/manifest.json','basket_rectangular',14,1,['wide','basket_rectangular_axis_sweep_20261128','basket_rectangular_xy_yaw_20_20261128','regular'])
# ensure at least a regular source if filtering yielded none
if sum(r['asset']=='basket_rectangular' for r in rows)<5: add_manifest(R/'joint_basket_suitcasewide_20261212/datasets/joint_v1/manifest.json','basket_rectangular',14,1)
# add two independently verified DAgger expert recovery suffixes, converting images only
for src in sorted((R/'dagger_trials').glob('basket_act_recovery_pilot_20261130_e*/placements/*/basket_rectangular/candidate0_repeat1/episode.hdf5')):
 with h5py.File(src,'r') as f:
  labels=f['behavior_source'][:].astype(str); starts=np.where(labels=='1')[0]
  if not len(starts): continue
  st=int(starts[0]); n=len(f['action'])-st; key=hashlib.sha256(str(src).encode()).hexdigest()[:16]; cache=D/'cache'/('dagger_'+key+'.hdf5')
  if not cache.exists():
   tmp=cache.with_suffix('.tmp.hdf5')
   with h5py.File(tmp,'w') as o:
    o['qpos']=f['observations/qpos'][st:];o['action']=f['action'][st:];o.create_dataset('phase',data=f['phase'].asstr()[st:],dtype=h5py.string_dtype('utf-8'))
    for name in ['head_front','wrist_left','wrist_right']:
     ds=o.create_dataset(name,(n,224,224,3),dtype='u1',chunks=(1,224,224,3),compression='lzf')
     for j in range(n):
      im=f['observations/images/'+name][st+j]; h,w=im.shape[:2];s=224/max(h,w);nw,nh=round(w*s),round(h*s);sm=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA);tile=np.zeros((224,224,3),np.uint8); tile[(224-nh)//2:(224-nh)//2+nh,(224-nw)//2:(224-nw)//2+nw]=sm;ds[j]=tile
    o.attrs['source_role']='expert_recovery_suffix';o.attrs['source_frame_start']=st;o.attrs['source_trial']=str(src)
   tmp.replace(cache)
  rows.append(dict(asset='basket_rectangular',id='dagger_'+key,task_id=0,pose_group='dagger_'+key,split='train',cache=str(cache),source=str(src),trial=str(src.parent),frames=n,xy_yaw=[0,0,0],regime='expert_recovery_suffix',source_role='expert_recovery_suffix'))
# dedup and stats
uniq=[];seen=set()
for r in rows:
 if r['cache'] not in seen: uniq.append(r);seen.add(r['cache'])
rows=uniq; vals={'qpos':[],'action':[]}
for r in rows:
 if r['split']!='train':continue
 with h5py.File(r['cache'],'r') as f: vals['qpos'].append(f['qpos'][:]);vals['action'].append(f['action'][:])
stats={}
for k,v in vals.items():
 x=np.concatenate(v).astype(np.float64);stats[k+'_mean']=x.mean(0).tolist();stats[k+'_std']=np.maximum(x.std(0),.01).tolist();stats[k+'_q01']=np.quantile(x,.01,axis=0).tolist();stats[k+'_q99']=np.quantile(x,.99,axis=0).tolist()
stats.update(joint_names=json.loads((R/'ground_lift_training_config.json').read_text())['policy_action_joint_names'],assets=sorted(set(r['asset'] for r in rows)),camera_names=['head_front','wrist_left','wrist_right'],image_size=224,image_processing='aspect-preserving resize with centered black padding; RGB',control_hz=20,correction_episodes=sum(r.get('source_role')=='expert_recovery_suffix' for r in rows),correction_source='independently verified DAgger expert recovery suffixes e016/e019')
scope=dict(episodes=len(rows),train_episodes=sum(r['split']=='train' for r in rows),validation_episodes=sum(r['split']=='validation' for r in rows),train_frames=sum(r['frames'] for r in rows if r['split']=='train'),validation_frames=sum(r['frames'] for r in rows if r['split']=='validation'),assets=stats['assets'],expanded_episodes=sum(r.get('regime')!='expert_recovery_suffix' for r in rows),correction_episodes=stats['correction_episodes'],sampling='uniform object then episode then time; correction suffix retained as train episodes',note='pilot dataset for closed-loop verification before broadening to all 12 objects')
for name,obj in [('manifest.json',rows),('stats.json',stats),('scope.json',scope)]: (D/name).write_text(json.dumps(obj,indent=2))
print('PILOT3_READY',json.dumps(scope),flush=True)