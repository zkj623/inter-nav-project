"""Reserve one eligible, currently unused GPU for a finite training job."""
from vcommon import *
from run_matrix import available
import subprocess as sp,fcntl,shutil,time
assert len(sys.argv)>=4 and Path(sys.argv[2]).name==sys.argv[2]
slot=list(map(int,sys.argv[1].split(',')))
for it in range(360):
 if (V/'PAUSE').exists():raise SystemExit('pause requested')
 g=available(slot)
 if g is not None:
  lock=(Path(os.environ['O'])/f'gpu{g}_simulation.lock').open('r')
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:lock.close();continue
  if shutil.disk_usage(V).free<350*2**30:raise SystemExit('disk')
  break
 if it%20==0:print('WAIT_FREE',it,flush=True)
 time.sleep(30)
else:raise SystemExit('no suitable GPU')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),VSLOT='train'+str(g),CACHE_SLOT='train'+str(g),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
cmd=['bash',str(V/'env/disk.sh'),os.environ['PY'],'-u','-B',str(V/'scripts'/sys.argv[2]),*sys.argv[3:]]
print('slot',g,'task',sys.argv[2:],flush=True)
ret=sp.run(cmd,env=env,cwd=ROOT).returncode
lock.close();sys.exit(ret)
