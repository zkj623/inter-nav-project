"""Reproduce the new upstream frozen manifest and verify each raw trial."""
from pathlib import Path
import sys,os,math,hashlib,subprocess,json,importlib.util
from collections import Counter
from v1_release import ROOT,R,V,read,sha,emit,table
D=ROOT/'src/navigation_v1'
SNAP=ROOT/'env/snapshot_navigation.json'
RSI=Path('/data20t/embodied/zkj/rsi-nav-private-migration-20261113')
EVAL=Path('/data20t/embodied/zkj/priority-rsi-feedback-20261207/harness/evaluation/evaluator.py')
MAN=D/'v1-evaluation-manifest.json'
COMMIT='3f68ee7f066e681ebec0b1878842189b26abf48e'
DESC='no_interaction_optimal'
def blob(f):
    b=f.read_bytes()
    return hashlib.sha1(('blob '+str(len(b))+'\x00').encode()+b).hexdigest()
def verify():
    assert __debug__ and os.stat('/tmp').st_dev==ROOT.stat().st_dev!=os.stat('/').st_dev
    snap=read(SNAP)
    assert snap['commit']==COMMIT and snap['branches'][snap['branch']]==COMMIT
    assert len(snap['files'])==25 and all(not (D/k).is_symlink() and blob(D/k)==z for k,z in snap['files'].items())
    assert all(k.name in snap['files'] for k in D.glob('*.py'))
    assert snap['upstream_manifest']==read(MAN)['manifest_sha256']
    return snap
def evaluator():
    assert blob(EVAL)=='605fd200f0b61925ec11d46115c490898f45c9c6'
    sp=importlib.util.spec_from_file_location('rsi_grscenes_evaluator',str(EVAL))
    fn=importlib.util.module_from_spec(sp);sp.loader.exec_module(fn)
    fn.validate_manifest(read(MAN))
    return fn
def freeze(out):
    doc=verify()
    assert out.parent==R and not out.exists()
    out.mkdir()
    def proc(cmd,name):
        with (out/name).open('w') as f:
            subprocess.run([sys.executable,'-B',*cmd],cwd=D,env={**os.environ,'PYTHONPATH':str(RSI)},stdout=f,stderr=subprocess.STDOUT,check=True)
    proc([D/'run_v1.py','--list'],'eligible.txt')
    ids=(out/'eligible.txt').read_text().splitlines()
    assert sorted(ids)==['S%02d-T%02d'%(i,k) for i in range(1,11) for k in (9,10)]
    m=read(MAN);assert len(m['tasks'])==100 and not m['reference_visible_to_agent']
    assert sorted(ids)==sorted(t['task_id'] for t in m['tasks'] if t['class']==DESC)
    src=read(D/'v1-inputs.json')
    for sid,fields in sorted(src.items()):
        assert all(sha(V/sid/k)==v for k,v in fields.items())
        proc([D/'run_v1.py',sid+'-T09','--check'],sid+'.log')
        print('RUNTIME',sid,'check OK',flush=True)
    for name in ['check_forward_planning','check_voronoi_guidance']:
        proc([D/(name+'.py')],name+'.log')
        print('TEST',name,'OK',flush=True)
    ev=evaluator()
    proc([EVAL,'freeze','--runtime-root',V,'--out',out/'frozen.json'],'freeze.log')
    assert sha(out/'frozen.json')==sha(MAN)
    assert ev.freeze_manifest(sorted(V.glob('S??/episodes.json')))==m
    published=read(V/'manifest.json')
    old={q['task_id']:q for q in published['tasks']}
    diff=[];split=Counter()
    fields=['task_id','episode_id','seed','class','start_xy_m','goal_xy_m','reference_length_m','source_episodes_sha256']
    for t in m['tasks']:
        before=old[t['task_id']]
        assert all(t[k]==before[k] for k in fields)
        assert src[t['scene_id']]['episodes.json']==t['source_episodes_sha256']
        split[t['split']]+=1
        diff.append(dict(task=t['task_id'],scene=t['scene_id'],old_room=before['scene_id'],changed_scene=int(t['scene_id']!=before['scene_id']),old_split=before['split'],split=t['split'],changed_split=int(t['split']!=before['split']),task_class=t['class'],eligible=int(t['task_id'] in ids),reference_length_m=t['reference_length_m']))
    table(out/'changes.csv',diff)
    report=dict(commit=COMMIT,snapshot=sha(SNAP),upstream_git_blobs=len(doc['files']),inputs=len(src)*2,eligible=ids,hash=sha(MAN),manifest=m['manifest_sha256'],old_hash=sha(V/'manifest.json'),official_evaluator=sha(EVAL),unchanged_fields=fields,tasks=len(diff),labels=sum(v['changed_scene'] for v in diff),changes=sum(v['changed_split'] for v in diff),split=split,verified=True,physical_execution_authorized=False)
    emit(out/'summary.json',report)
    print('FROZEN',len(ids),len(diff),report['labels'],report['changes'],dict(split),flush=True)
def episode(t,d):
    ev=evaluator()
    tr=read(d/'trajectory.json');rr=read(d/'result.json')
    assert rr.get('task')==t['task_id'] and isinstance(tr,list) and (d/'navigation-audit.json').is_file()
    r=dict(episode_id=t['episode_id'],task_sha256=ev.digest(t),status='completed',result=rr,trajectory=tr)
    return r,ev.evaluate_episode(t,r)
def review(d,tid):
    verify()
    assert d.parent==R and d.name.startswith('nav3_')
    meta=read(R/'navcheck01/summary.json')
    assert meta['verified'] and tid in meta['eligible'] and meta['hash']==sha(MAN)
    t=next(t for t in read(MAN)['tasks'] if t['task_id']==tid)
    sid=t['scene_id']
    spec=read(d/'task.json');launch=read(d/'launch.json')
    assert launch['G2_TASK_ID']==spec['id']==tid and spec['start_position_m'][:2]==t['start_xy_m'] and spec['goal_position_m'][:2]==t['goal_xy_m']
    assert launch['G2_SCENE_RUNTIME']==str(V/sid) and launch['G2_MAX_SIM_SECONDS']=='180' and launch['G2_RECORD']=='0'
    assert launch['inputs']==read(D/'v1-inputs.json')[sid] and all(sha(V/sid/k)==v for k,v in launch['inputs'].items())
    assert launch['G2_STANDBY_CONFIG']==str(D/'standby_preparation_config.json') and sha(d/'standby_preparation_config.json')==sha(D/'standby_preparation_config.json')
    assert str(V/sid/'physics_only.usdc') in (d/'scene.usda').read_text()
    assert all(sha(D/n)==v for n,v in read(d/'source-hashes.json').items())
    code=int((d/'return_code.txt').read_text())
    nav=read(d/'navigation-audit.json');fwd=read(d/'forward-motion-audit.json')
    assert code==int(not nav['passed']) and all(nav['checks'].values())==nav['passed']
    record,judged=episode(t,d)
    samples=record['trajectory'];result=record['result']
    assert result['task']==tid and not result['reference_path_supplied'] and not result['offline_grid_supplied'] and not result['base_pose_teleport_after_reset']
    assert not result.get('error') and all(x['t']<y['t'] for x,y in zip(samples,samples[1:]))
    paths=['launch.json','task.json','pose-source.json','result.json','trajectory.json','contacts.json','self-contacts.json','navigation-audit.json','forward-motion-audit.json','voronoi-guidance.json','events.json','source-hashes.json','return_code.txt']
    mode=Counter(q.get('engine','no_engine') for q in read(d/'voronoi-guidance.json'))
    summary=dict(task=tid,split=t['split'],commit=COMMIT,hash=sha(MAN),task_hash=record['task_sha256'],status=judged['status'],reason=result['reason'],return_code=code,passed=nav['passed'],reached=bool(judged.get('success')),reference_spl=judged.get('reference_spl'),reference_m=t['reference_length_m'],support=nav['support_force_points'],non_support=nav['non_support_force_points'],sim_s=nav['simulation_seconds'],final_m=nav['final_distance_m'],path_m=nav['actual_path_length_m'],forward=fwd.get('forward_distance_fraction'),tilt=nav['maximum_tilt_deg'],checks=len(nav['checks']),passed_checks=sum(nav['checks'].values()),modes=mode,samples=len(samples),hashes={n:sha(d/n) for n in paths},physical_execution_authorized=False,scope='Pure navigation. Upstream run_v1.py unchanged. Goal stopping and contact audit reported separately. Reference SPL uses all-parked distances, not a collision-free interaction optimum.')
    emit(d/'evaluated.json',judged);emit(d/'summary.json',summary)
    print('NAV3',tid,summary['status'],summary['reason'],summary['passed'],summary['non_support'],summary['reference_spl'],flush=True)
if __name__=='__main__':
    what=sys.argv[1]
    if what=='verify':verify()
    elif what=='freeze':freeze(Path(sys.argv[2]).resolve())
    elif what=='review':review(Path(sys.argv[2]).resolve(),sys.argv[3])
    else:raise ValueError(what)
