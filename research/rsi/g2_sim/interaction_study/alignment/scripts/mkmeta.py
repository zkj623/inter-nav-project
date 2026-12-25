"""Assemble a control ledger for the frozen comparison and auxiliary diagnostics."""
from pathlib import Path
from dataset import *
from score import score
from photo_adapt import *
import h5py
from PIL import Image

R=L/'results'; D=L/'reports'
def first(job):
 with h5py.File(next((R/job).rglob('episode.partial.hdf5')),'r')as h:
  images=[]
  for k in CAMERAS:
   a=h['observations/images/'+k][0];s=224/max(a.shape[:2]);x,y=round(a.shape[1]*s),round(a.shape[0]*s)
   small=cv2.resize(a,(x,y),interpolation=cv2.INTER_AREA)
   v=np.zeros((224,224,3),dtype=np.uint8)
   row=(224-y)//2;col=(224-x)//2
   v[row:row+y,col:col+x]=small
   images.append(v)
  return np.array(images)
def run():
 jobs=['repro01']+[x['job']for x in rows(R/'final/physics.csv')]+[x['job']for x in rows(R/'stations/stations.csv')]+['scene0803','scene0804','scene0805']
 assert len(set(jobs))==len(jobs)==58
 checks=[];photo=[]
 for job in jobs:
    d=R/job
    record=read(d/'summary.json')
    path=d/'trials'/record['trial'];a=read(path/'result.json')
    assert record['sim_rc']==0 and a['source_sha256']==record['runner']
    assert a['robot_fixed_to_world'] and a['object_attachment']is False
    assert record['sha256']==a['policy_evaluation']['sha256']==read(R/'protocol/protocol.json')['policy_sha']
    assert record['policy']=='wb19c' and record['policy_calls']>0
    assert record['scorer']==sha(L/'scripts/score.py')
    group='reference' if job=='repro01' else 'station'if job.startswith('station')else 'room' if job.startswith('scene')else 'paired'
    if group!='paired':
        assert all(v==record[k]for k,v in score(path,record['episode'],record['sha256']).items())
    checks.append(dict(job=job,group=group,task=record['episode']['id'],gpu=record['gpu'],completed=int(record['complete_success']),
                    strict_complete=int(record['complete_success']and record['strict_3s_hold']),terminal=int(record['harness_success']),
                    failure=record['failure']or'',n_calls=record['policy_calls'],max_lift_m=record['max_lift_m'],
                    nonhand=int(record['nonhand_collision']),room_extra=a.get('room_extra',''),wall_s=record['wall_s'],
                    code=record['runner'],policy=record['sha256'],raw_sha=sha(path/'result.json'),summary_sha=sha(d/'summary.json')))
    if group=='room' or job=='station_nominal_90_v1':
        v=first(job)
        adj=v
        if job=='scene0805':
            spec=read(d/'camera_lut.json');tb=build_tables(histograms(v),np.asarray(read(R/'act_camera/train_reference.json')['histograms']))
            assert spec['reference']==sha(R/'act_camera/train_reference.json')
            assert np.array_equal(tb,spec['tables']) and hashlib.sha256(v.tobytes()).hexdigest()==spec['input_digest']
            adj=adapt(v,tb);assert np.allclose(means(adj),spec['after'])
        rgb=cv2.imread(str(path/'head_front_raw_probe.jpg'))
        photo.append(dict(job=job,exposure_mean=rgb.mean(),exposure_sd=rgb.std(),image_digest=hashlib.sha256(v.tobytes()).hexdigest(),
                   **{k:v for k,v in zip(CAMERAS,means(v))},**{'adjusted_'+k:v for k,v in zip(CAMERAS,means(adj))}))
 d=read(R/'scene0802/trials'/next((R/'scene0802/trials').rglob('result.json')).relative_to(R/'scene0802/trials'))
 assert d['failure']=='PREPARATION_NOT_SETTLED'
 print('pre-action rejection',d['failure'],d['prepared_max_tracking_error_rad'])
 table(D/'episode_ledger.csv',checks)
 table(D/'sensor_shift.csv',photo)
 print('scored',Counter(q['group']for q in checks),'extra',sum(t['nonhand']for t in checks))
 print('illumination',[(p['job'],round(p['head_front'],1),round(p['adjusted_head_front'],1)) for p in photo])
 print('wall hours by group',[(g,round(sum(t['wall_s'] for t in checks if t['group']==g)/3600,2)) for g in ['paired','room','station','reference']])
if __name__=='__main__':run()
