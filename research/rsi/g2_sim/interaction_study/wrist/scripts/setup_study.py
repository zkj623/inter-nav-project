"""Bind the eight previous physical layouts byte for byte. Calibration/execution remain separate."""
from vcommon import *
import ast,datetime
old=Path(os.environ['OLDV'])
assert old.stat().st_dev==V.stat().st_dev!=Path('/').stat().st_dev
def prepare():
    (V/'protocol/sets').mkdir(exist_ok=True)
    f=V/'scripts/run_episode.py';src=f.read_text()
    assert 'GPUS=[3,6,1,5,2,0,7,4]'in (X/'wb19eval.py').read_text()
    assert src.count('assert 0<=i<=4')==1
    code=src.replace('assert 0<=i<=4','assert i in (3,6,1,5,2,0,7,4)  # GPU list from the upstream wb19 evaluator')
    code=code.replace('range(240)','range(480)')
    ast.parse(code);q=V/'scripts/wrist_episode.py'
    if not q.exists():q.write_text(code)
    assert q.read_text()==code
    oldp=read(old/'adjust/tests/track_batched.json');revp=read(old/'adjust/tests/mirror.json')
    offsets={'f':oldp['modes']['track_correct']['offsets_mm'],'r':revp['modes']['mirror_track']['offsets_mm']}
    orders={'a':[(rooms[0],'r'),(rooms[0],'f'),(rooms[1],'f'),(rooms[1],'r')],
            'b':[(rooms[2],'f'),(rooms[2],'r'),(rooms[3],'r'),(rooms[3],'f')]}
    assert all(np.array_equal(offsets['f'][k],-np.asarray(offsets['r'][k]))for k in rooms)
    plan={'f':{},'r':{}}
    data=rows(old/'release/all_trials.csv')
    hist=[]
    for name,sign in [('track_correct','f'),('mirror_track','r'),('reach_lead','f'),('mirror_lead','r')]:
        for t in rooms:
            r=next(k for k in data if k['mode']==name and k['task']==t)
            p=old/'runs'/r['job']
            assert sha(p/'init/basket_woven.json')==r['plan']==plan[sign].get(t,r['plan'])
            assert sha(p/'summary.json')==r['score_sha']
            plan[sign][t]=r['plan']
            hist.append(dict(mode=name,sign=sign,task=t,job=r['job'],passed=r['passed'],strict=r['strict'],terminal=r['terminal'],plan=r['plan'],scene=r['scene'],result=r['result_sha']))
    table(V/'protocol/history.csv',hist)
    save(V/'protocol/layouts.json',dict(queue=sha(V/'scripts/wrist_queue.py'),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         order=orders,offsets_mm=offsets,plan=plan,simulation_only=True,cadence=10,base=cksha,
         runner=sha(ROOT/'scripts/transfer_live.py'),episode=sha(q),scoring=sha(V/'scripts/score_pinned.py'),
         primary='strict = full success with additional four-finger force hold. Secondary full and terminal recorded separately.',
         intent='Same room, plan, grade, joint limits, shift and cameras as previous reference. First scorable trial for each configuration in each layout. Only simulation.',
         inputs='Current triple RGB 224x224, current measured qpos16, asset class, fixed calibration and own numeric memory only.'))
    print('prepared',sha(V/'protocol/layouts.json'))
def bind(tag,source,server=None,files=(),params=None):
    h={}
    for suffix in ('f','r'):
        m=tag+'_'+suffix
        cfg=read(V/'protocol'/(source+'.json'))
        assert all(sha(V/k)==digest for k,digest in cfg['files'].items())
        cfg['name']=m
        cfg['server']=server or cfg['server']
        if params:cfg['params'].update(params)
        cfg['params']['probe']='pose_study'
        for k in ['scripts/wrist_episode.py','env/disk.sh',cfg['server']]+list(files):cfg['files'][k]=sha(V/k)
        spec=V/'protocol'/(m+'.json')
        save(spec,cfg);h[m]=sha(spec)
    save(V/'protocol/sets'/(tag+'.json'),dict(tag=tag,protocols=h,parent=source,
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=sha(V/'protocol/layouts.json')))
    print(tag,h)
if __name__=='__main__':
    prepare()
    bind('base','track_correct')
    bind('prior','reach_lead')
