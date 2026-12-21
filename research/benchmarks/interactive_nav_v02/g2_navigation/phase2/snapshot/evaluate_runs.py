import runpy,os,json,ast
from pathlib import Path
def read(path):return json.loads(path.read_text())
ev=runpy.run_path(os.environ['E'])
m=read(Path(os.environ['Y'])/'manifest.json')
ev['validate_manifest'](m)
for task in ('S01-T10','S01-T08'):
 spec=next(t for t in m['tasks'] if t['task_id']==task)
 p=Path(task)
 if task=='S01-T10':
  record={'status':'completed','result':read(p/'result.json'),'trajectory':read(p/'trajectory.json')}
  scope='original pure navigation launcher'
 else:
  p=p/'trial1'
  if not (p/'done').is_file():continue
  lines=Path('interact.log').read_text().splitlines()
  before=ast.literal_eval(next(x[7:] for x in lines if x.startswith('BEFORE ')))
  tr=[before]+read(p/'trajectory.json')
  t=[dict(t=r['t'],position=r['base'][:2],linear_speed=r['speed'],angular_speed=r['angular'])for r in tr]
  ok=any(x.startswith('GOAL 10 ')for x in lines)
  result=dict(success=ok,task=task,reason='goal_reached_and_stopped' if ok else 'diagnostic_incomplete',
              base_pose_teleport_after_reset=False,simulation_seconds=t[-1]['t'])
  record=dict(status='completed',result=result,trajectory=t)
  scope='diagnostic only: known O03 pose and scripted approach, grasp, relocation and clearance. Initial measured t=0 sample read from BEFORE log. No autonomous interaction claim.'
  record['scope']=scope
  (p/'evaluation-input.json').write_text(json.dumps(record))
 res=ev['evaluate_episode'](spec,record)
 res['scope']=scope
 (p/'evaluation.json').write_text(json.dumps(res,indent=2))
 print(task,res['status'],res.get('sampled_path_length_m'),res.get('final_distance_m'),res.get('error'))
