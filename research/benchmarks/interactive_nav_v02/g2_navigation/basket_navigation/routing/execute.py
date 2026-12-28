"""Run one R02 + nav10 episode from its geometry decision, then collect the original audit."""
from prepare import *
import fcntl,re
from types import SimpleNamespace
sys.path.insert(0,str(R/'general'))
import cache_guard as guard
def tagof(t):return 'rnq'+t[1:3]+t[-2:]
def pure(t,gpu,tag):
    nav=navigator()
    assert tag==tagof(t) and 0<=int(gpu)<=4
    r=read(D/'ready'/(t+'.json'))
    assert r['mode']=='navigate' and r['policy']=='nav10' and not (D/'HOLD').exists()
    scene=nav.RUNTIME/r['runtime']
    nav.check_inputs(scene,nav.MODEL,nav.RSI)
    assert sha(scene/'physics_only.usdc')==r['scene']
    out=R/'results'/('bkexp_'+tag)
    ret=nav.run(SimpleNamespace(out=out,gpu=int(gpu),model=nav.MODEL,rsi=nav.RSI,seconds=180),scene,r['request'])
    assert (ret==0)==read(out/'navigation-audit.json')['passed']
def cleanup(tag):
    assert re.fullmatch('rnq(0[1-9]|10)(0[1-9]|10)',tag)
    c=R/('state'+tag)/'omnicache'
    with (guard.G/'omnicache.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not c.exists():return
        # Original cache safety checks, only after the waited-on child has exited.
        def finished(k,initial):
            if k!=tag:return False
            record=read(D/'logs'/(tag+'.exit'))
            return record['slot']==tag and 'rc' in record and k not in guard.running()
        guard.terminal=finished
        guard.release(tag)
        if c.exists() and finished(tag,False):
            path,entries=guard.safe(tag)
            assert not entries
            (path/tag).rmdir()
            path.rmdir()
        assert not c.exists(),str(c)
def validate(t,tag,r):
    if r['mode']=='navigate':
        out=R/'results'/('bkexp_'+tag)
        spec=read(out/'task.json')
        assert all(spec[k]==v for k,v in r['request'].items())
        conf=read(out/'launch.json')
        assert conf['G2_TASK_ID']==t and conf['G2_MAX_SIM_SECONDS']=='180'
        assert conf['inputs']==read(N/'v1-test-inputs.json')[r['runtime']]
        assert conf['PYTHONPATH'].split(':')[0]==str(N)
        assert (out/'trajectory.json').stat().st_size>0 and not read(out/'result.json').get('error')
        for f,s in read(out/'source-hashes.json').items():assert sha(N/f)==s,f
        path=out/'navigation-audit.json'
        score=read(path)
        assert score['passed']==all(score['checks'].values())
        assert len(score['checks'])>=10
        why=read(out/'result.json').get('reason')
    else:
        out=A/'runs'/('bkexp_'+tag)
        path=A/'runs'/('bkgrade_'+tag)/'summary.json'
        meta=read(out/'manifest.json'); score=read(path)
        assert meta['source']==r['summary'] and meta['runtime']==r['runtime'] and meta['task']==t
        assert score['task']==t and score['profile']=='ideal_torso' and not score['urdf_success']
        assert score['source']==out.name and not meta['physical_execution_authorized']
        for f in V.glob('*.py'):
            if f.name in ('batch_run.py','sense.py','terrain.py'):continue
            assert sha(f)==sha(out/f.name),f
        sp.run(['sha256sum','-c','--quiet',out/'inputs.sha256'],check=True)
        assert score['passed']==all(score['checks'].values())
        why=read(out/'result.json').get('stop_reason')
    return dict(task=t,mode=r['mode'],tag=tag,status='pass' if score['passed'] else 'fail',reason='' if score['passed'] else why or ','.join(k for k,v in score['checks'].items()if not v),evidence=str(path.relative_to(R)),digest=sha(path),reuse=False,policy=r['policy'])
def run(t,gpu,tag):
    if (D/'HOLD').exists():raise RuntimeError('paused')
    assert __debug__ and tag==tagof(t)
    assert re.fullmatch('S(0[1-9]|10)-T(0[1-9]|10)',t)
    r=read(D/'ready'/(t+'.json'))
    assert t==r['task'] and not r.get('no_plan') and not (D/'scores'/(t+'.json')).exists()
    sp.run(['sha256sum','-c','--quiet',D/'lock.sha256'],check=True)
    assert r==decide(t), 'R02 observation or decision changed'
    outlog=D/'logs'/(tag+'.log')
    for h in [A/'runs',R/'results']:
        for prefix in ['bkexp_','bkgrade_']:assert not (h/(prefix+tag)).exists()
    assert not (R/('state'+tag)).exists()
    if r['mode']=='navigate':
        args=[sys.executable,'-Bu',str(Path(__file__).resolve()),'nav',t,gpu,tag]
    else:
        assert r['mode']=='interact'
        assert sha(A/'multi'/r['group']/t/'summary.json')==r['summary']
        args=['bash','general/r02/run.sh',r['group'],t,gpu,tag,'run']
    with outlog.open('xb')as out:
        p=sp.run(['bash','scripts/disk.sh',*args],env=dict(os.environ,CACHE_SLOT=tag,CUDA_DEVICE_ORDER='PCI_BUS_ID'),stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL)
    save(D/'logs'/(tag+'.exit'),dict(slot=tag,rc=p.returncode))
    cleanup(tag)
    assert p.returncode==0,p.returncode
    q=validate(t,tag,r)
    save(D/'scores'/(t+'.json'),q)
    print(time.ctime(),q,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='nav':pure(*sys.argv[2:])
    else:run(*sys.argv[1:])
