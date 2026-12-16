"""Run independent scene processes on approved GPUs and preserve every failure."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

ap=argparse.ArgumentParser()
for n in ('runtime','template','model','out'):ap.add_argument('--'+n,type=Path,required=True)
ap.add_argument('--existing-s01-pid',type=int)
a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
script=Path(__file__).with_name('check_genie2_endpoints.py')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code_hash=sha(script)
if a.existing_s01_pid:
 command=Path(f'/proc/{a.existing_s01_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
 assert str(script.name) in command and str(a.out/'checks/S01') in command
protocol={'runtime':str(a.runtime),'runtime_manifest_sha256':sha(a.runtime/'manifest.json'),'runtime_protocol_sha256':sha(a.runtime/'protocol.json'),'checker_sha256':code_hash,'robot_asset_sha256':sha(a.model/'robot_assets/g2_contact_inertia_fixed.usdc'),'prepared_robot_sha256':sha(a.template/'robot.usdc'),'standby_config_sha256':sha(a.template/'standby_preparation_config.json'),'expected_tasks':100,'expected_checks':300,'physical_gpus':[0,2,3],'forbidden_gpus':[5,6,7],'physics_hz':120,'measurements_hz':10,'hold_seconds':5,'start_turn_degrees':90,'goal_approach_m':.75,'stopped_linear_m_s':.03,'stopped_angular_rad_s':.05,'stopped_seconds':1.,'maximum_tilt_deg':5,'initial_hold_maximum_drift_m':.05,'maximum_held_joint_error_rad':.05,'contact_impulse_threshold_ns':.001,'near_obstacle_flag_m':.05,'maximum_goal_stop_error_m':.1,'approach_screen_margin_m':.025,'scope':'Endpoint initialization, 90-degree start turn, goal standby and 0.75m local physical arrival. Required-task goal states have original objects parked. Not full navigation/manipulation trials. Low obstacle projection is diagnostic only. No base teleport after each trial begins.'}
(a.out/'validation-protocol.json').write_text(json.dumps(protocol,indent=2))
slots=[{'gpu':0},{'gpu':2},{'gpu':3}]
if a.existing_s01_pid:slots[0].update(scene='S01',pid=a.existing_s01_pid,process=None,started=time.time())
queue=[f'S{i:02}' for i in range(2 if a.existing_s01_pid else 1,10)];done=[]
def launch(slot,sid):
 env=os.environ.copy();gpu=slot['gpu'];env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(gpu+1)),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4')
 log=(a.out/(sid+'.log')).open('w')
 cmd=[sys.executable,'-u',str(script),'--runtime',str(a.runtime),'--template',str(a.template),'--model',str(a.model),'--out',str(a.out/'checks'/sid),'--scene',sid,'--gpu',str(gpu)]
 p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 slot.update(scene=sid,pid=p.pid,process=p,log=log,started=time.time());print('LAUNCH',sid,'GPU',gpu,'PID',p.pid,flush=True)
def finish(slot):
 sid=slot['scene'];records=list((a.out/'checks'/sid).glob(sid+'-T??-*.json'))
 valid=len(records)==30 and all(json.loads(p.read_text()).get('runner_sha256')==code_hash for p in records)
 status={'scene':sid,'records':len(records),'complete':valid,'physical_gpu':slot['gpu'],'wall_seconds':time.time()-slot['started']}
 done.append(status)
 if slot.get('log'):slot['log'].close()
 print('DONE',status,flush=True);slot.clear();slot['gpu']=status['physical_gpu']
 (a.out/'suite-progress.json').write_text(json.dumps(done,indent=2))
 if not valid:raise RuntimeError('Incomplete scene '+sid+'; inspect its log')
while queue or any('scene' in s for s in slots):
 for slot in slots:
  if 'scene' in slot:
   p=slot['process'];alive=p.poll() is None if p else Path(f"/proc/{slot['pid']}").exists()
   if not alive:finish(slot)
   elif time.time()-slot['started']>7200:raise TimeoutError(slot['scene'])
  if 'scene' not in slot and queue:launch(slot,queue.pop(0))
 time.sleep(5)
# The largest scene never competes with another process belonging to this suite.
solo={'gpu':0};launch(solo,'S10');solo['process'].wait(timeout=7200);finish(solo)
(a.out/'suite-complete.json').write_text(json.dumps({'complete':len(done)==10,'scenes':done,'checker_sha256':code_hash},indent=2))
