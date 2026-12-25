from pathlib import Path
import fcntl,subprocess as sp,sys,time,json,shutil
from probe import ready
from dataset import L,X,TR,sha,save,read
from score_open import score
import os
R=L/'results'
job=sys.argv[1]
assert job=='s01open01'
out=R/job
source=R/'scene0803'
a=read(source/'request.json');c=a['episode']
c['id']=job;c['cohort']='diagnostic_open_loop'
ref=R/'reference_action/absolute.npy'
assert sha(ref)==read(ref.parent/'provenance.json')['actions']
out.mkdir()
(out/'trials').mkdir();(out/'init').mkdir()
shutil.copyfile(source/'init/basket_woven.json',out/'init/basket_woven.json')
assert sha(out/'init/basket_woven.json')==c['plan_sha256']
save(out/'request.json',a)
for i in range(240):
 if (L/'STOP_AFTER_CURRENT').exists():raise RuntimeError('Stop requested')
 if ready():break
 if i%20==0:print('WAIT_FREE_GPU',i)
 time.sleep(30)
else:raise RuntimeError('no free GPU')
env=dict(os.environ,G2_JOB=job,G2_PLACEMENT='custom',CACHE_SLOT='act')
env.pop('CUDA_VISIBLE_DEVICES',None)
for gpu in (4,2,3,0,1):
 lock=(Path(os.environ['O'])/f'gpu{gpu}_simulation.lock').open('r')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:lock.close();continue
 stats=sp.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).split(',')
 if int(stats[0])>21000 and int(stats[1])<=10:break
 lock.close()
else:raise RuntimeError('no free GPU')
runner=L/'scripts/open_runner.py'
cmd=['bash','scripts/disk.sh',os.environ['PY'],'-B','-u',str(runner),'--asset',c['asset'],'--plan-dir',c['plan'],
 '--candidate','0','--gpu',str(gpu),'--run',job,'--checkpoint',str(ref),'--policy-url','unused',
 '--duration','80','--execute','10']
print('open-loop only',gpu,job,flush=True)
start=time.time()
with (out/'isaac.log').open('x')as log:
 result=sp.run(cmd,cwd=L,env=env,stdout=log,stderr=sp.STDOUT,timeout=3600)
trial=next((out/'trials').rglob('result.json')).parent
d=read(trial/'result.json')
assert d['robot_fixed_to_world']and not d['object_attachment']
assert d['room_condition']['stage']==read(R/'room_s01t08_v2/meta.json')['prepared']and not d.get('light_diagnostic')
assert 'policy_evaluation'not in d
record=score(trial,c,sha(ref))
record.update(scope='NOT an ACT rollout. Reference action replay from successful nominal empty-scene trial.',wall_s=time.time()-start,rc=result.returncode,
                max_joint_clips=d['open_loop_evaluation']['clipped'],gpu=gpu,room_extra=d['room_extra'],s01_support=d['room_support'],
                reference_sha=sha(ref),runner=sha(runner),source=sha(trial/'result.json'))
save(out/'summary.json',record)
save(L/'reports/open_loop.json',record)
print('OPEN CONTROL',record,flush=True)
