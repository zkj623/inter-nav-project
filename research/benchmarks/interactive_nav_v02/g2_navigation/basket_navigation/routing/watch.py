"""R02 + nav10, pure-navigation queue. Wait 30 min if all eligible GPUs are busy."""
from execute import *
import shutil
LOCK='c99a646efdbdcb0528e901ef84f190881020ed94291a2561cbc77be624700fe3'
WAIT=1800

def log(*args):print(time.strftime('%F %T'),*args,flush=True)
def jobs():
    assert __debug__
    f=D/'batch.json'
    assert sha(f)==LOCK
    m=read(f)
    assert m['adapter']==sha(D/'lock.sha256')
    sp.run(['sha256sum','--quiet','--check',D/'lock.sha256'],check=True)
    work={}
    for job in m['jobs']:
        t=job['task']
        p=D/'ready'/(t+'.json')
        assert sha(p)==job['input']
        r=read(p)
        assert job['mode']==r['mode']=='navigate' and r['policy']=='nav10'
        assert choose({'sets':r},r['stages'])=='navigate'
        work[t]=r
    assert len(work)==20
    return work

def available():
    raw=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=25)
    info=[tuple(map(int,line.split(','))) for line in raw.splitlines()]
    ram=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])/1048576
    free=shutil.disk_usage(R).free/2**30
    cards=[(m-u*35,i) for i,m,u in info if i in (2,3,4) and m>=12500 and u<70]
    gpu=max(cards)[1] if cards and ram>=78 and free>=160 else None
    log('GPU/MiB/%',info,'RAM GiB',round(ram),'disk GiB',round(free),'selected',gpu)
    save(D/'gpu.json',dict(time=time.time(),cards=info,ram=ram,disk=free,selected=gpu))
    return gpu

def report(work,state,active=None,wake=None):
    rows=[]
    passed=0
    pending=[]
    for t,r in work.items():
        f=D/'scores'/(t+'.json')
        if not f.exists():
            pending.append(t)
            rows.append([t,'running' if active==t else 'pending','','',''])
            continue
        q=read(f)
        assert q['task']==t and q['mode']=='navigate' and q['tag']==tagof(t) and not q['reuse']
        assert q['digest']==sha(R/q['evidence']) and q['status'] in ('pass','fail')
        assert not (R/('state'+q['tag'])/'omnicache').exists()
        a=read(R/q['evidence'])
        assert a['passed']==(q['status']=='pass')
        passed+=int(a['passed'])
        rows.append([t,q['status'],a.get('final_distance_m',''),q['reason'],q['evidence']])
    tmp=D/'results.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as o:
        w=csv.writer(o)
        w.writerow(['任务','结果','终点误差(m)','未通过原因','评分文件'])
        w.writerows(rows)
    tmp.replace(D/'results.csv')
    save(D/'status.json',dict(batch=LOCK,pid=os.getpid(),state=state if pending else 'complete',
        time=time.strftime('%F %T'),next_check=time.strftime('%F %T',time.localtime(wake)) if wake else None,
        active=active,passed=passed,scored=len(work)-len(pending),total=len(work)))
    return pending

def main():
    lock=(D/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    work=jobs()
    hold=D/'HOLD'
    while not hold.exists():
        remaining=report(work,'checking')
        if not remaining:
            log('DONE',read(D/'status.json'))
            return
        try:gpu=available()
        except (OSError,sp.SubprocessError,ValueError) as exc:
            log('GPU query unavailable',str(exc))
            gpu=None
        if gpu is None:
            wake=time.time()+WAIT
            report(work,'waiting',wake=wake)
            while time.time()<wake and not hold.exists():
                time.sleep(min(15,max(0,wake-time.time())))
            continue
        if hold.exists():break
        t=remaining[0]
        tag=tagof(t)
        dest=D/'logs'/(tag+'.host')
        report(work,'running',active=t)
        log('START',t,gpu)
        with dest.open('xb') as out:
            rc=sp.call([sys.executable,'-Bu',str(D/'execute.py'),t,str(gpu),tag],
                       stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT)
        if rc or not (D/'scores'/(t+'.json')).is_file():
            report(work,'error',active=t)
            raise RuntimeError('inspect '+str(dest))
        log('AUDIT',t,read(D/'scores'/(t+'.json'))['status'])
    report(work,'paused')

if __name__=='__main__':main()
