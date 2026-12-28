"""One unmodified pipeline, fresh depth, one physical rollout per eligible request.
Use from project root. Pure navigation is excluded before computing any plan.
"""
import csv,sys,time,os,hashlib,re,fcntl,json,subprocess as sp,shutil,traceback
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=Path.cwd()
assert D.parent==ROOT/'general'
VERSION=D.name
W=ROOT/'general'/('run-'+VERSION)
A=ROOT/'agents/vision'
C=A/'multi'/VERSION
V=ROOT/'results'/('capture'+VERSION)
tasks=[f'S{i:02}-T{j:02}' for i in range(1,11)for j in range(1,9)]
read=lambda p:json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def emit(p,d):
 tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
 tmp.write_text(json.dumps(d,ensure_ascii=False,indent=1));tmp.replace(p)
def tag(t):return VERSION+t[1:3]+t[-2:]
def state(t):
 p=W/(t+'.json')
 return read(p) if p.exists() else {'task':t,'status':'waiting','tag':tag(t)}
def save(j):
 j['updated']=time.time();emit(W/(j['task']+'.json'),j)
def grade_dir(t):return A/'runs'/('bkgrade_'+tag(t))
def run_dir(t):return A/'runs'/('bkexp_'+tag(t))
def score(t):
 run=run_dir(t);grade=grade_dir(t)
 g=read(grade/'summary.json');r=read(run/'result.json');m=read(run/'manifest.json')
 assert all(v['task']==t and v['profile']=='ideal_torso' and not v['physical_execution_authorized'] for v in (g,r,m))
 assert m['plan']==VERSION+'/'+t and m['source']==sha(C/t/'summary.json')
 assert len(m['keys'])>=1
 for f in D.glob('*.py'):
  if f.name in ['batch_run.py','sense.py','terrain.py']:continue
  assert sha(run/f.name)==sha(f),f
 assert not g.get('error'),g.get('error')
 bad=[k for k,v in g['checks'].items() if not v]
 wrists=[];stages=[]
 for i,h in enumerate(g['stages']):
  b=read(grade/f'step{i}/summary.json');assert h['passed']==b['passed'] and len(b['checks'])>=38
  bad.extend(f'{i}.{k}'for k,v in b['checks'].items() if not v)
  p=run/f'step{i}'
  if (p/'wrist.json').is_file():wrists.append(read(p/'wrist.json'))
  stages.append([h['track'],h['last_phase'],h['passed']])
 if g['passed']:
  assert r['complete'] and not r['error'] and not bad and len(wrists)==len(m['keys'])==len(stages)
  assert all(v[2]for v in stages)
 return dict(status='pass' if g['passed']else 'fail',reason=str(r.get('error')or bad[:5] or '')[:220],phase=stages[-1][1] if stages else 'startup',checks_failed=bad,steps=stages,wrists=wrists,loads=len(m['keys']),sha=sha(grade/'summary.json'),record=str(grade/'summary.json'))
def verify():
 assert sha(D/'SHA256SUMS')==(W/'version.txt').read_text().strip()
 sp.run(['sha256sum','--check','--quiet',str(D/'SHA256SUMS')],check=True)
def report(final=False):
 rows=[];groups={};counts=Counter()
 for t in tasks:
  j=state(t);s=j['status']
  assert j['task']==t and j['tag']==tag(t)
  if final:
   assert s in ['pass','fail','no_plan'],j
   assert j['version']==sha(D/'SHA256SUMS') and j['depth']==sha(V/t[:3]/'tracks.json')
   assert j['decision']==sha(C/t/'decision.json')
   if s!='no_plan':
    e=score(t)
    assert all(j[k]==v for k,v in e.items())
   else:assert not (C/t/'summary.json').exists() and not run_dir(t).exists()
  counts[s]+=1
  k=t[:3]
  v=groups.setdefault(k,[0,0,0]);v[0]+=s=='pass';v[1]+=s in ('pass','fail');v[2]+=s=='no_plan'
  rows.append([t,s,j.get('loads',''),j.get('phase',''),j.get('reason',''),tag(t),j.get('depth',''),j.get('decision',''),j.get('record',''),j.get('sha','')])
 data=dict(version=sha(D/'SHA256SUMS'),time=time.strftime('%F %T'),counts=counts,total=80,by_scene=groups,rate=counts['pass']/80 if final else None,complete=final)
 emit(W/'score.json',data)
 tmp=W/('scores.'+str(os.getpid()))
 with tmp.open('w',encoding='utf-8-sig',newline='')as f:
  out=csv.writer(f);out.writerow(['任务','结果','计划搬运次数','最后阶段','未通过原因','编号','感知SHA256','决策SHA256','证据文件','证据SHA256']);out.writerows(rows)
 tmp.replace(W/'scores.csv')
 print(time.strftime('%F %T'),dict(counts),flush=True)
def device(active):
 ram=int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])//1048576
 # Account for the tail of the previous sealed run, if any.
 c=Counter(active)
 for folder in (ROOT/'general').glob('run-r[0-9][0-9]'):
  if folder==W:continue
  for f in folder.glob('S*-T*.json'):
   item=read(f)
   if item['status']=='running' and Path('/proc',str(item['pid'])).exists():c[item['gpu']]+=1
 if ram<82 or shutil.disk_usage('.').free<55*2**30 or sum(c.values())>=(13 if ram>105 else 11):return
 text=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 options=[]
 for line in text.strip().splitlines():
  i,m,u=map(int,line.split(','))
  if i in [2,3,4,5,6] and u<46 and m>10240 and c[i]<4:options.append((c[i],-m,i))
 if options:return min(options)[-1]
def go():
 lock=(W/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 verify();identity=sha(D/'SHA256SUMS')
 plans={};jobs={};last=0;stamp=0
 for sid in sorted({t[:3]for t in tasks}):
  queue=[t for t in tasks if t.startswith(sid) and state(t)['status']=='waiting']
  if not queue:continue
  with (W/(sid+'.log')).open('a')as f:
   plans[sid]=sp.Popen(['bash','scripts/disk.sh',sys.executable,'-Bu',str(D/'batch_run.py'),'map',*queue],stdout=f,stderr=sp.STDOUT)
 assert not any(state(t)['status']=='running' for t in tasks)
 while True:
  for sid,p in list(plans.items()):
   if p.poll() is not None:
    print(time.ctime(),'MAP',sid,p.returncode,flush=True);del plans[sid]
  for t,p in list(jobs.items()):
   if p.poll() is None:continue
   j=state(t)
   try:
    assert p.returncode==0,p.returncode
    j.update(score(t))
   except Exception as e:
    j.update(status='error',reason=str(e)[:250]);traceback.print_exc()
   save(j);del jobs[t];stamp=0
   print(time.ctime(),'END',t,j['status'],j.get('reason',''),flush=True)
  ready=[]
  for t in tasks:
   j=state(t)
   if j['status']=='waiting':
    d=C/t;decision=d/'decision.json'
    if decision.exists() and time.time()-decision.stat().st_mtime>2:
     j.update(version=identity,depth=sha(V/t[:3]/'tracks.json'),decision=sha(decision))
     if (d/'summary.json').exists():
      meta=read(d/'summary.json');assert meta['task']==t
      j.update(status='ready',loads=len(meta['stages']))
     else:
      q=read(decision);j.update(status='no_plan',phase='planning',reason='no feasible motion' if q['plan'] else q['next_step'],record=str(decision),sha=sha(decision))
     save(j)
    elif t[:3] not in plans and not decision.exists():
     j.update(status='error',reason='planner exited without decision');save(j)
   if j['status']=='ready':ready.append((-j['loads'],t))
  if time.time()-stamp>60:report();stamp=time.time()
  if not ready and not jobs and not plans and all(state(t)['status']!='waiting' for t in tasks):break
  if ready and not (W/'HOLD').exists() and time.time()-last>=20:
   gpu=device([state(t)['gpu']for t in jobs])
   if gpu is not None:
    _,t=min(ready);j=state(t)
    assert not run_dir(t).exists() and not grade_dir(t).exists()
    with (W/(t+'.log')).open('x')as f:
     p=sp.Popen(['bash','scripts/disk.sh','bash',str(D/'run.sh'),VERSION,t,str(gpu),tag(t)],stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CACHE_SLOT=tag(t),CUDA_DEVICE_ORDER='PCI_BUS_ID'))
    jobs[t]=p;last=time.time();j.update(status='running',gpu=gpu,pid=p.pid,start=last);save(j)
    print(time.ctime(),'START',t,gpu,p.pid,flush=True)
  time.sleep(4)
 verify();report();print('JOBS ENDED')
if __name__=='__main__':
 if sys.argv[1]=='map':
  sid=sys.argv[2][:3]
  if not (V/sid/'tracks.json').exists():sp.run([sys.executable,'-Bu',str(D/'sense.py'),sid],check=True)
  assert read(V/sid/'tracks.json')['complete']
  sp.run([sys.executable,'-Bu',str(D/'relay.py'),VERSION,*sys.argv[2:]],check=True)
 elif sys.argv[1]=='go':go()
 elif sys.argv[1]=='final':verify();report(True)
 else:report()
