"""Reproduce the frozen ACT protocol in the isolated data volume. One model, one pose."""
from pathlib import Path
import os, sys, hashlib, math, json, time, re, socket, subprocess as sp, fcntl
import urllib.request
from score_pinned import score
L,X,ROOT,C,OVERNIGHT=(Path(os.environ[k])for k in ('LAB','X','TR','CODE','O'))
case,model=sys.argv[1:3]
job=os.environ['G2_JOB']
out=Path(os.environ['V'])/'runs'/job
assert __debug__ and re.fullmatch('[a-z0-9_]+',job) and not (out/'summary.json').exists()
assert os.path.samefile(ROOT/'policy_trials',out/'trials') and out.stat().st_dev!=Path('/').stat().st_dev
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def save(k,v):
 t=out/(k+'.part');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(out/(k+'.json'))
def timed(*a): print(time.strftime('%F %T'),*a,flush=True)
def read(p):return json.loads(p.read_text())
import csv
trials=list(csv.DictReader((C/'records/basket_trials.csv').open()))
weights={t['sha256']for t in trials if t['group']==model and t['asset']=='basket_woven'}
assert len(weights)==1 and (model in ('wb19a','wb19b','wb19c','wb19d','wb19e','j180'))
ck=X/'runs'/model/('step_180000.pt' if model=='j180' else 'step_065000.pt')
cksha=sha(ck)
assert cksha in weights and sha(X/'act_policy_server.py')==os.environ['VISION_SERVER_SHA']
assert sha(X/'g2_act_model.py')==sha(C/'act/woven/g2_act_model.py')
runner=L/'scripts/transfer_live.py'
protocol=read(X/'evaluation/wb19c/summary.json')
assert sha(runner)=='e01f93d0c7412e6f9ad7b86b57741ab5e717182131450956126f5961562c863a'
request=read(out/'request.json')
assert request['protocol']==os.environ['OVERLAY_SHA'] and model=='wb19c'
c=request['episode']
assert c['id']==case and c['asset']=='basket_woven' and c['candidate']==0 and c['duration']==80
assert c['plan']=='woven_xy90_20261217_v1/plans/xy17_w_002'
asset=c['asset']
plan=ROOT/c['plan']/(asset+'.json')
assert sha(plan)==c['plan_sha256'] and os.path.samefile(plan,out/'init'/'basket_woven.json')
T=ROOT/'policy_trials'/job/c['plan']/asset/f"candidate{c['candidate']}_repeat1"
assert not T.exists()
import shutil
assert shutil.disk_usage(L).free>350*2**30
def free(i):
 line=sp.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 m,u=map(int,line.strip().split(','))
 return m>21000 and u<=10
for i in [int(os.environ['VISION_GPU'])]:
 assert i in (3,6,1,5,2,0,7,4)  # GPU list from the upstream wb19 evaluator
 if not free(i):continue
 lock=(OVERNIGHT/f'gpu{i}_simulation.lock').open('r')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:lock.close();continue
 if not free(i):lock.close();continue
 gpu=i;break
else:sys.exit('NO_FREE_GPU')
timed('stage',job,case,model,'gpu',gpu,cksha[:9])
env=dict(os.environ);env.pop('CUDA_VISIBLE_DEVICES',None)
env['NO_PROXY']=env['no_proxy']='127.0.0.1,localhost'
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
url=f'http://127.0.0.1:{port}'
cmd=[sys.executable,'-u',str(runner),'--asset',asset,'--plan-dir',c['plan'],'--candidate',str(c['candidate']),'--gpu',str(gpu),'--run',job,'--checkpoint',str(ck),'--policy-url',url,'--duration',str(c['duration']),'--execute','10']
meta=dict(job=job,episode=c,policy=model,gpu=gpu,sha256=cksha,runner=sha(runner),scorer=sha(Path(__file__).parent/'score_pinned.py'),launch=sha(Path(__file__)),server=sha(X/'act_policy_server.py'),source_eval=sha(X/'wb19eval.py'),executed_per_call=10)
save('protocol',meta)
with (out/'server.log').open('x') as f:
 server=sp.Popen([sys.executable,'-u',str(X/'act_policy_server.py'),'--port',str(port)],stdout=f,stderr=sp.STDOUT,env={k:env[k]for k in ('PATH','LD_LIBRARY_PATH','PYTHONNOUSERSITE','HOME','TMPDIR','TMP','TEMP','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','XDG_CONFIG_HOME','V','VISION_MODE','VISION_SPEC','G2_JOB','PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS') if k in env}|dict(CUDA_VISIBLE_DEVICES=str(gpu),NO_PROXY='127.0.0.1,localhost'))
try:
 for _ in range(480):
  if server.poll()is not None:raise RuntimeError('server failed')
  try:
   with socket.create_connection(('127.0.0.1',port),timeout=1):break
  except OSError:time.sleep(.5)
 req=urllib.request.Request(url+'/load',data=json.dumps(dict(checkpoint=str(ck))).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=360)as response: info=json.load(response)
 assert info['sha256']==cksha and info['chunk']==50
 timed('ACT ready')
 start=time.time()
 with (out/'isaac.log').open('x')as log:
  rc=sp.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=sp.STDOUT,timeout=4200).returncode
 timed('sim rc',rc)
 summary=score(T,c,cksha)
 summary['vision_mode']=os.environ['VISION_MODE']
 summary['vision_config_sha']=os.environ['VISION_SPEC']
 summary.update(meta,sim_rc=rc,wall_s=time.time()-start,trial=str(T.relative_to(ROOT/'policy_trials')))
 save('summary',summary)
 timed(case,summary['complete_success'],summary['strict_3s_hold'],summary['failure'],summary['max_lift_m'],summary['policy_calls'])
finally:
 server.terminate()
 try:server.wait(timeout=30)
 except sp.TimeoutExpired:server.kill();server.wait()
