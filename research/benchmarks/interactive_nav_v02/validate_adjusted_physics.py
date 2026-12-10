"""Check initial and parked layouts on allowed physical GPUs only."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--workers',type=int,default=1,choices=(1,2));a=ap.parse_args()
    if a.gpu not in range(5):raise ValueError('Physical GPUs 5, 6 and 7 are forbidden')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    def check_scene(i):
        results=[]
        folder=a.out/f'S{i:02d}';deadline=time.monotonic()+1800
        while not (folder/'scaling_validation.json').exists():
            if time.monotonic()>deadline:raise TimeoutError(str(folder)+' is not built')
            time.sleep(5)
        for parked in (False,True):
            stem='physics_parked_smoke' if parked else 'physics_smoke';report=folder/(stem+'.json')
            stage=folder/('physics_parked.usdc' if parked else 'physics_only.usdc');stage_hash=hashlib.sha256(stage.read_bytes()).hexdigest()
            if not report.exists():
                cmd=[sys.executable,str(Path(__file__).with_name('smoke.py')),'--scene-dir',str(folder),'--gpu',str(a.gpu)]+(['--parked'] if parked else [])
                print(folder.name,stem,'starting GPU',a.gpu,flush=True)
                with (folder/(stem+'.log')).open('w') as log:
                    result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=420)
                if result.returncode or not report.exists():raise RuntimeError(str(folder)+' '+stem+' simulator failed')
                with (folder/(stem+'.log')).open(errors='replace') as log:oom=any('Out of GPU memory' in line for line in log)
                if oom:
                    history=a.out/'validation_history'/folder.name;history.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(report),str(history/(str(time.time_ns())+'-render-oom.json')))
                    raise RuntimeError(str(folder)+' GPU allocation failed; retry this state with no concurrent simulator')
            data=json.loads(report.read_text())
            assert data.get('input_stage_sha256',stage_hash)==stage_hash,'Stale physics report for '+str(stage)
            data.update(physical_gpu=a.gpu,cuda_visible_devices='0,1,2,3,4',input_stage_sha256=stage_hash);report.write_text(json.dumps(data,indent=2));results.append(data)
            print(folder.name,stem,data['passed'],flush=True)
        ep=folder/'episodes.json';d=json.loads(ep.read_text());d['physics_validation']='passed_initial_and_parked_passive_settling' if all(x['passed'] for x in results[-2:]) else 'failed_passive_settling';ep.write_text(json.dumps(d,indent=2,ensure_ascii=False))
        return results
    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for scene_results in pool.map(check_scene,range(1,10)):
            results.extend(scene_results)
            (a.out/'physics_validation.json').write_text(json.dumps({'passed':len(results)==20 and all(x['passed'] for x in results),'scenes':results,'scope':'Initial and parked object passive settling: 240 steps at 120 Hz; no robot execution validation'},indent=2))
    # S10 has the largest scene and must not compete with another scene's renderer.
    results.extend(check_scene(10))
    (a.out/'physics_validation.json').write_text(json.dumps({'passed':len(results)==20 and all(x['passed'] for x in results),'scenes':results,'scope':'Initial and parked object passive settling: 240 steps at 120 Hz; no robot execution validation'},indent=2))

if __name__=='__main__':main()
