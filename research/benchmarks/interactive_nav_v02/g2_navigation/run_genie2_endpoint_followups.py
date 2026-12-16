"""Resume-safe endpoint follow-ups, optionally overlapping completed scenes."""
import argparse,hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from queue import Empty,Queue
from pathlib import Path
ap=argparse.ArgumentParser()
for n in ('runtime','template','model','out'):ap.add_argument('--'+n,type=Path,required=True)
ap.add_argument('--early-gpu',type=int,choices=range(5))
a=ap.parse_args();code=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
while not (a.out/'validation-protocol.json').exists():time.sleep(5)
protocol=json.loads((a.out/'validation-protocol.json').read_text())
assert sha(code/'check_genie2_endpoints.py')==protocol['checker_sha256']
hashes={'confirmations':protocol['checker_sha256'],'goal-region':sha(code/'check_genie2_goal_region.py')}
def run(sid,tasks,gpu,kind):
    script='check_genie2_goal_region.py' if kind=='goal-region' else 'check_genie2_endpoints.py';out=a.out/kind/sid
    def valid(task):
        mode='goal_approach' if kind=='goal-region' else 'start_hold_turn';p=out/(task+'-'+mode+'.json')
        return p.exists() and json.loads(p.read_text()).get('runner_sha256')==hashes[kind]
    result={'scene':sid,'kind':kind,'tasks':tasks,'gpu':gpu,'records':len(tasks)}
    if all(valid(t) for t in tasks):return dict(result,resumed=True)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(gpu+1)),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4')
    cmd=[sys.executable,'-u',str(code/script),'--runtime',str(a.runtime),'--template',str(a.template),'--model',str(a.model),'--out',str(out),'--scene',sid,'--gpu',str(gpu),'--tasks',*tasks]
    if kind=='confirmations':cmd+=['--hard-reset','--modes','start_hold_turn']
    print('FOLLOWUP',kind,sid,tasks,'GPU',gpu,flush=True)
    with (a.out/(kind+'-'+sid+'.log')).open('a') as log:completed=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    assert completed.returncode==0 and all(valid(t) for t in tasks),(sid,kind,completed.returncode)
    print('FOLLOWUP_DONE',kind,sid,flush=True);return result

def groups_for(scenes):
    goals={};confirms={};always={'S01-T02','S03-T01','S04-T07','S07-T01'}
    for sid in scenes:
        files=list((a.out/'checks'/sid).glob(sid+'-T??-*.json'))
        if len(files)!=30:continue
        for p in sorted(files):
            d=json.loads(p.read_text());assert d['runner_sha256']==protocol['checker_sha256']
            if d['mode']=='goal_approach' and not d['passed']:goals.setdefault(sid,[]).append(d['task'])
            if d['mode']=='start_hold_turn' and (d['task'] in always or not (d.get('initial_hold') or {}).get('passed')):confirms.setdefault(sid,[]).append(d['task'])
    return goals,confirms

early=[]
if a.early_gpu is not None and not (a.out/'suite-complete.json').exists():
    goals,confirms=groups_for([f'S{i:02}' for i in range(1,9)])
    jobs=[(s,t,'goal-region') for s,t in goals.items()]+[(s,t,'confirmations') for s,t in confirms.items()]
    for sid,tasks,kind in jobs:
        if (a.out/'suite-complete.json').exists():break
        early.append(run(sid,tasks,a.early_gpu,kind))
deadline=time.monotonic()+4*3600
while not (a.out/'suite-complete.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Primary suite incomplete')
    time.sleep(5)
assert json.loads((a.out/'suite-complete.json').read_text())['complete']
goals,confirms=groups_for([f'S{i:02}' for i in range(1,11)])
provenance={'primary_checker_sha256':hashes['confirmations'],'goal_region_checker_sha256':hashes['goal-region'],'goal_region_tasks':goals,'independent_hard_reset_confirmations':sorted(t for ts in confirms.values() for t in ts),'early_completed_jobs':early,'scope':'Additional safe stops within the official goal tolerance; primary center tests retained. Every initial-hold anomaly and selected reset regressions independently confirmed with full resets.'}
provenance['preexisting_result_files']=[str(p.relative_to(a.out)) for kind in ('goal-region','confirmations') for p in sorted((a.out/kind).glob('S*/*-T??-*.json'))]
(a.out/'followup-protocol.json').write_text(json.dumps(provenance,indent=2))
jobs=[(s,t,'goal-region') for s,t in goals.items() if s!='S10']+[(s,t,'confirmations') for s,t in confirms.items() if s!='S10']
pending=Queue()
for job in jobs:pending.put(job)
def worker(gpu):
    results=[]
    while True:
        try:s,t,k=pending.get_nowait()
        except Empty:return results
        results.append(run(s,t,gpu,k))
with ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(worker,0),pool.submit(worker,2)]
    results=[row for future in futures for row in future.result()]
if 'S10' in goals:results.append(run('S10',goals['S10'],0,'goal-region'))
if 'S10' in confirms:results.append(run('S10',confirms['S10'],0,'confirmations'))
(a.out/'followups-complete.json').write_text(json.dumps({'complete':True,'results':results},indent=2))
