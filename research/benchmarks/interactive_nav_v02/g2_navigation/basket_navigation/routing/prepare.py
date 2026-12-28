"""Prepare unified inputs. Decisions never receive a benchmark label."""
import sys,os,json,csv,time,hashlib,subprocess as sp
from pathlib import Path
from mode import choose
D=Path(__file__).resolve().parent
R=D.parents[1];assert R==Path.cwd()
A=R/'agents/vision'; N=R/'nav10/g2_navigation'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1));tmp.replace(f)

V=R/'general/r02'
def navigator():
    sys.path.insert(0,str(N))
    import run_v1_test as nav
    assert nav.HERE==N
    return nav

def decide(t):
    import relay as rel
    assert Path(rel.__file__).resolve().parent==V
    rel.setup()
    data=rel.loadtask(t)
    decision=rel.plain(data['decision_log'])
    mode=choose(decision,data['stages'])
    actual=data['task']
    assert actual['id']==t
    row=dict(task=t,mode=mode,obs=data['obs_sha'],decision=data['decision'],
             request=actual,guard=decision['sets']['guard'],nominal=decision['sets']['nominal'],
             stages=len(data['stages']))
    if mode=='navigate':
        nav=navigator()
        s=nav.RUNTIME/t.split('-')[0]
        ep=next(a for a in read(s/'episodes.json')['tasks'] if a['id']==t)
        assert all(ep[k]==v for k,v in actual.items())
        nav.check_inputs(s,nav.MODEL,nav.RSI)
        row.update(runtime=s.name,scene=sha(s/'physics_only.usdc'),policy='nav10')
    elif mode=='interact':
        b=A/'multi/r02'/t
        assert read(b/'decision.json')==decision,t
        row.update(group='r02',policy='r02')
        if (b/'summary.json').is_file():
            meta=read(b/'summary.json')
            assert meta['original_request']==actual
            assert [v['key'] for v in meta['stages']]==[v['key'] for v in data['stages']]
            rt=sorted(rel.R.glob('bkrt_'+t+'_[23]0'))[-1]
            row.update(summary=sha(b/'summary.json'),runtime=rt.name)
        else:
            assert read(R/'general/run-r02'/(t+'.json'))['status']=='no_plan'
            row.update(no_plan=True)
    else:raise RuntimeError('inconclusive geometry '+t)
    return row

def single(t):
    row=decide(t)
    save(D/'ready'/(t+'.json'),row)
    return t,row['mode']

def prepare():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    for k in ['ready','logs','scores']:(D/k).mkdir(exist_ok=True)
    assert not (D/'batch.json').exists()
    tasks=['S%02d-T%02d'%(i,j) for j in range(1,11) for i in range(1,11)]
    with ProcessPoolExecutor(4) as pool:
        jobs={pool.submit(single,t):t for t in tasks}
        for job in as_completed(jobs):
            try:print('READY',*job.result(),flush=True)
            except Exception:
                import traceback
                print('ERROR',jobs[job],flush=True)
                traceback.print_exc()
    assert len(list((D/'ready').glob('*.json')))==len(tasks)
if __name__=='__main__':prepare()
