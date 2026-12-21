"""Step all twenty prebuilt v1-test overlays in Isaac Sim without a renderer loop."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

def trial(folder, parked):
    from pxr import Usd, UsdUtils, UsdPhysics, PhysxSchema
    import omni.physx
    sim=omni.physx.get_physx_simulation_interface()
    api=omni.physx.get_physx_interface()
    file=folder/('physics_parked.usdc' if parked else 'physics_only.usdc')
    stage=Usd.Stage.Open(str(file))
    stage.SetEditTarget(stage.GetSessionLayer())
    scene=stage.GetPrimAtPath('/World/PhysicsScene')
    PhysxSchema.PhysxSceneAPI.Apply(scene).CreateTimeStepsPerSecondAttr(120)
    cache=UsdUtils.StageCache.Get()
    sid=cache.Insert(stage)
    items=json.loads((folder/'episodes.json').read_text())['objects']
    roots=['/World/Objects/'+o['instance_id'] for o in items]
    def read(path):
        state=api.get_rigidbody_transformation(path)
        if not state['ret_val']:
            raise RuntimeError(path)
        return np.array(state['position']),np.array(state['rotation'])
    reports=[]
    try:
        sim.attach_stage(sid.ToLongInt())
        for step in range(240):
            sim.simulate(1/120,step/120)
            sim.fetch_results()
            if step==238:
                previous=[read(root)[0] for root in roots]
        for root,o,last in zip(roots,items,previous):
            p,q=read(root)
            start=np.array(o['parking_position_m' if parked else 'position_m'])
            drift=float(np.linalg.norm((p-start)[:2]))
            tilt=math.degrees(math.acos(float(np.clip(1-2*np.dot(q[:2],q[:2]),-1,1))))
            speed=float(np.linalg.norm(p-last)*120)
            ok=drift<.025 and -.03<p[2]-start[2]<-.001 and speed<.1 and tilt<5
            reports.append(dict(instance_id=o['instance_id'],asset_id=o['asset_id'],initial_position=start.tolist(),
                final_position=p.tolist(),final_orientation_wxyz=np.roll(q,1).tolist(),tilt_degrees=tilt,
                xy_drift_m=drift,last_step_speed_m_s=speed,passed=bool(ok)))
    finally:
        sim.detach_stage()
        cache.Erase(sid)
    report=dict(scene=folder.name,state='parked' if parked else 'initial',steps=240,physics_dt=1/120,
                stage_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),objects=reports,
                passed=all(x['passed'] for x in reports),scope='passive basket settling, no robot')
    dest=folder/('physics_parked_smoke.json' if parked else 'physics_smoke.json')
    dest.write_text(json.dumps(report,indent=2))
    print('SETTLE',folder.name,report['state'],report['passed'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runtime',type=Path)
    parser.add_argument("--state",choices=["initial","parked","both"],default="both")
    parser.add_argument("--scenes",nargs="+")
    parser.add_argument('--gpu',type=int,choices=range(5),default=1)
    args=parser.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':args.gpu,'physics_gpu':args.gpu,'multi_gpu':False})
    try:
        for ep in sorted(args.runtime.resolve().glob('S*/episodes.json')):
            if args.scenes and ep.parent.name not in args.scenes:
                continue
            for parked in ([False,True] if args.state=="both" else [args.state=="parked"]):
                trial(ep.parent,parked)
    finally:
        app.close()
