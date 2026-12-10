"""Serial passive settling of the new revision, restricted to physical GPUs 0-4."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--gpu',type=int,required=True);args=ap.parse_args()
    if args.gpu not in range(5):raise ValueError('GPU 5, 6, 7 are forbidden for this revision')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    results=[]
    for i in range(1,11):
        folder=args.out/f'S{i:02d}'
        deadline=time.monotonic()+600
        while not (folder/'scaling_validation.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Scene build incomplete '+str(folder))
            time.sleep(2)
        report=folder/'physics_smoke.json'
        if not report.exists():
            print(folder.name,'starting passive check on GPU',args.gpu,flush=True)
            with (folder/'physics_smoke.log').open('w') as log:
                try:
                    result=subprocess.run([sys.executable,str(Path(__file__).with_name('smoke.py')),
                        '--scene-dir',str(folder),'--gpu',str(args.gpu)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=420)
                    if result.returncode and not report.exists():raise RuntimeError('Simulator exited '+str(result.returncode))
                except (subprocess.TimeoutExpired,RuntimeError) as exc:
                    failure={'scene':folder.name,'passed':False,'execution_status':'infrastructure_error','error':str(exc)}
                    (folder/'physics_check_error.json').write_text(json.dumps(failure,indent=2));results.append(failure)
        if report.exists():
            result=json.loads(report.read_text());result['physical_gpu']=args.gpu;result['cuda_visible_devices']='0,1,2,3,4'
            report.write_text(json.dumps(result,indent=2));results.append(result)
            ep=folder/'episodes.json';d=json.loads(ep.read_text());d['physics_validation']='passed_initial_passive_settling' if result['passed'] else 'failed_initial_passive_settling';ep.write_text(json.dumps(d,indent=2,ensure_ascii=False))
            print(folder.name,'passive check:',result['passed'],flush=True)
        aggregate={'passed':len(results)==10 and all(r['passed'] for r in results),'scenes':results,
            'scope':'new initial layouts only, 240 steps at 120 Hz; robot starts, navigation, manipulation and parked stability not validated'}
        (args.out/'physics_validation.json').write_text(json.dumps(aggregate,indent=2))

if __name__=='__main__':main()
