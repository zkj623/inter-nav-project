"""Build the paired, one-step interaction benchmark and train only the camera regressor here.
No test labels are used for fitting the regressor. Distances are cm in the fixed ACT frame.
"""
import os, json, csv, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2

L=Path(os.environ['LAB'])
C=Path(os.environ['CODE'])
X=Path(os.environ['X'])
TR=Path(os.environ['TR'])
RECORDS=C/'records'
MODELS=['wb19c','wb19a','wb19b','wb19d','wb19e','j180']
TARGET='basket_woven'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x')as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda v:v.tolist())
def rows(p):
 with Path(p).open()as f:return list(csv.DictReader(f))
def table(p,data):
 with Path(p).open('x',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
def image_features(file):
 # At the common ACT home pose the lower central field of view contains the rim.
 # Photometric moments are intentionally specific to the woven basket.
 pic=cv2.imread(str(file))
 if pic is None or pic.shape!=(400,640,3):raise ValueError('invalid calibrated probe')
 crop=pic[150:,160:480,:].astype('f')
 chroma=crop[:,:,2]-crop[:,:,0]
 feat=[]
 for threshold in (35.,45.,50.,55.,60.,65.):
  row,col=np.nonzero(chroma>threshold)
  if not 10000<len(row)<78000:raise ValueError('insufficient color support')
  feat.extend([row.mean(),col.mean(),len(row),row.std(),col.std()])
 return np.array(feat,dtype=float)
def apply(cal,feat):
 z=(np.asarray(feat)-cal['mean'])/cal['sd']
 return z@np.asarray(cal['coef'])+cal['offset']
def fit(x,y,alpha):
 mean=x.mean(0);sd=x.std(0).clip(min=1e-5);z=(x-mean)/sd;offset=y.mean(0)
 return dict(mean=mean,sd=sd,coef=np.linalg.solve(z.T@z+alpha*np.eye(len(mean)),z.T@(y-offset)),offset=offset)
def metrics(y,h):
 d=np.linalg.norm(y-h,axis=1)*10
 return {**dict(n=len(d),mean_mm=d.mean(),median_mm=np.median(d),p90_mm=np.quantile(d,.90),max_mm=d.max()),'axis_mae_mm':(10*abs(y-h)).mean(axis=0)}
def check_top(poses):
 for t in poses:
  plan_path=TR/t['plan']/(TARGET+'.json')
  assert sha(plan_path)==t['plan_sha256']
  p=read(plan_path)['plans'][t['candidate']]
  yield np.r_[p['object_position'][:2],p['object_yaw_deg']]
def build(out):
 inventory=rows(RECORDS/'basket_trials.csv')
 poses=[t for t in read(X/'cases.json') if t['asset']==TARGET]
 ids=[r['id'] for r in poses]
 assert len(poses)==len(set(ids))==36
 xy=np.array([r['xy_yaw'] for r in poses])
 world=np.stack(list(check_top(poses)))
 origin=world-xy/[100.,100.,1.]
 print('origin spread',np.ptp(origin,axis=0),origin.mean(0))
 assert np.all(np.ptp(origin,axis=0)<1e-5) and np.max(abs(xy[:,2]))<1.e-6
 wb=read(RECORDS/'wb19plan.json')
 for k,g in wb['groups'].items():
  assert not (set(ids)&set(g['train']+g['validation']))
 screens=[];success=[];strict=[];all_trials=[];collisions=[];sha_model={}
 for tag in MODELS+['wb19c_repeat']:
  col=[x for x in inventory if x['asset']==TARGET and x['group']==tag]
  by={x['id']:x for x in col}
  assert len(col)==36 and set(by)==set(ids)
  col=[by[i]for i in ids]
  digests={q['sha256']for q in col};assert len(digests)==1
  sha_model[tag]=next(iter(digests))
  for t,f in zip(poses,col):
   assert t['plan_sha256']==f['plan_sha256'] and np.allclose(t['xy_yaw'],json.loads(f['xy_yaw']))
   assert all(f[k]in ('True','False')for k in ['complete_success','nonhand_collision','strict_3s_hold','truncated'])
   good=f['complete_success']=='True';force=f['strict_3s_hold']=='True'
   assert not good or (f['truncated']=='False'and f['nonhand_collision']=='False')
   all_trials.append(dict(pose=t['id'],skill=tag,complete=int(good),strict_and_complete=int(good and force),max_lift_m=f['max_lift_m'],truncated=f['truncated'],failure=f['failure'],calls=f['policy_calls'],plan_sha256=f['plan_sha256'],weight_sha256=f['sha256']))
  success.append([int(x['complete_success']=='True')for x in col])
  strict.append([int(x['strict_3s_hold']=='True' and x['complete_success']=='True')for x in col])
  collisions.append([int(x['nonhand_collision']=='True')for x in col])
 assert sha_model['wb19c']==sha_model['wb19c_repeat']
 # The camera regression sees *only* first-probe RGB and pose labels from separate expert demos.
 train={}
 for ds in ('pair','wb19c','wb21k'):
  manifest=read(RECORDS/'datasets'/ds/'manifest.json')
  for m in manifest:
   if m['asset']!=TARGET:continue
   assert m['id']not in ids and np.min(np.linalg.norm(xy-np.asarray(m['xy_yaw']),axis=1))>1.e-6
   if m['split']=='train':
    key=tuple(m['xy_yaw'])
    train.setdefault(key,m)
 z=list(train.values())
 assert len(set(t['id'] for t in z))==len(z)
 trainx=np.stack([image_features(Path(t['trial'])/'head_front_raw_probe.jpg')for t in z])
 trainy=np.array([t['xy_yaw'][:2]for t in z])
 # Tune regularization by leave-one-out on expert calibrations alone.
 loo={}
 for alpha in (.001,.01,.1,1.,10.,100.):
  pred=[]
  for i in range(len(z)):
   mask=np.arange(len(z))!=i
   pred.append(apply(fit(trainx[mask],trainy[mask],alpha),trainx[i]))
  loo[alpha]=float(np.linalg.norm(np.array(pred)-trainy,axis=1).mean()*10)
 alpha=min(loo,key=loo.get)
 params=fit(trainx,trainy,alpha)
 files={r['id']:Path(r['trial'])/'head_front_raw_probe.jpg'for r in read(X/'evaluation/wb19c/summary.json')}
 observed=np.stack([apply(params,image_features(files[k]))for k in ids])
 print('calibration',len(trainx),'expert LOO mm',loo,'ACT independent 36',metrics(xy[:,:2],observed))
 print('historical complete',np.array(success).sum(1),'fourpad and complete',np.array(strict).sum(1))
 print('all success',np.sum(np.array(success)[:-1].min(0)),'oracle',np.sum(np.array(success)[:-1].max(0)))
 out.mkdir(exist_ok=False,parents=True)
 save(out/'camera.json',dict(**params,alpha=alpha,loo_mm=loo,training=len(z),common_origin=origin.mean(0),scope='640x400 head_front_raw_probe.jpg, fixed standby, woven basket, yaw=90 deg'))
 save(out/'camera_test.json',metrics(xy[:,:2],observed))
 table(out/'calibration.csv',[dict(demo=m['id'],x_cm=m['xy_yaw'][0],y_cm=m['xy_yaw'][1],sha256=sha(Path(m['trial'])/'head_front_raw_probe.jpg'))for m in z])
 table(out/'outcomes.csv',all_trials)
 table(out/'obs.csv',[dict(pose=p['id'],cohort=p['cohort'],x_cm=xy[i,0],y_cm=xy[i,1],u_cm=observed[i,0],v_cm=observed[i,1],frame_sha256=sha(files[p['id']]))for i,p in enumerate(poses)])
 save(out/'matrix.json',dict(ids=ids,skills=MODELS,x_rgb_cm=observed,x_label_cm=xy[:,:2],cohort=[p['cohort']for p in poses],success=np.array(success[:-1]).T,strict=np.array(strict[:-1]).T,collision=np.array(collisions[:-1]).T,C_repeat=success[-1],strict_C_repeat=strict[-1],weight_sha=sha_model,source_sha=sha(RECORDS/'basket_trials.csv')))
if __name__=='__main__':
 import sys
 build(Path(sys.argv[1]))
