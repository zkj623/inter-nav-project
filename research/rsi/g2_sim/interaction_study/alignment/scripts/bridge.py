"""Read-only adapter from the Phase 2 planner to a fixed-base ACT admission proposal.
Never send a command or override an upstream guard. Coordinates use a Z-up world.
"""
from pathlib import Path
import math,json,os,argparse
import numpy as np
from grpo import design
from train import probs

def rotation(yaw_rad):
    c,s=math.cos(yaw_rad),math.sin(yaw_rad)
    return np.array([[c,-s],[s,c]])

def suggest(track,base_xy,base_yaw_rad,calibration,model):
    result=dict(physical_execution_authorized=False,scope='pregrasp candidate only; check IK, scene, actuator limits, and instance/axis again')
    if track.get('physical_execution_authorized') is not False:
        raise ValueError('expected an explicitly non-executable track')
    if track.get('asset')!='basket_woven':
        return dict(result,decision='unsupported_asset')
    if track.get('status')!='ordered_review':
        return dict(result,decision='reobserve_handles')
    pose=np.asarray(track['xy'],float)
    base=np.asarray(base_xy,float)
    angle=float(track['yaw'])
    if pose.shape!=(2,) or base.shape!=(2,) or not np.isfinite([*pose,*base,angle,base_yaw_rad]).all():
        raise ValueError('invalid pose units or values')
    rot=rotation(base_yaw_rad)
    origin=np.asarray(calibration['common_origin'],float)
    obs=rot.T@(pose-base)
    delta=(obs-origin[:2])*100.
    yaw_error=(angle-math.degrees(base_yaw_rad)-origin[2]+180.)%360.-180.
    nominal=pose-rot@origin[:2]
    result.update(local_xy_m=obs.tolist(),offset_cm=delta.tolist(),yaw_error_deg=yaw_error,
                  nominal_base_xy_m=nominal.tolist(),base_yaw_rad=base_yaw_rad)
    if abs(yaw_error)>1.:
        return dict(result,decision='resolve_180'if abs(yaw_error)>179 else 'unsupported_yaw')
    # Gate gross extrapolation. Pure translations within the table are still estimates.
    if delta[0]<-5.3 or delta[0]>9.5 or abs(delta[1])>4.5 or np.linalg.norm(delta)>10.:
        return dict(result,decision='outside_docking_domain')
    p=float(probs(model['align_grpo'],delta,model['align_ref']).mean(0)[0,1])
    needs_shift=p>.5 and np.linalg.norm(delta)>=model['dead_cm']
    return dict(result,decision='review_redock' if needs_shift else 'review_current',
                p_request_alignment=p,requested_base_xy_m=(nominal if needs_shift else base).tolist())

def from_task(task,camera,model):
    if task.get('physical_execution_authorized') is not False:
        raise ValueError('execution status required')
    p=(task.get('pose_screen')or{}).get('proposal')
    base=dict(task=task['task'],original_decision=task['decision'],physical_execution_authorized=False)
    if not p:
        return dict(base,status='no_stance')
    track=task['contacts'][p['key']]
    if p.get('physical_execution_authorized') is not False or p['asset']!=track['asset'] or p['task']!=task['task'] or track['track']!=p['key']:
        raise ValueError('proposal/observation mismatch')
    theta=math.radians(p['base_yaw_deg'])
    if math.dist(p['expected_xy'],track['xy'])>.002:raise ValueError('pose inconsistency')
    stand=suggest(track,p['stand'],theta,camera,model)
    pick=suggest(track,p['pick'],theta,camera,model)
    if 'nominal_base_xy_m' not in pick:return dict(base,status=pick['decision'])
    station=suggest(track,pick['nominal_base_xy_m'],theta,camera,model)
    return dict(base,key=p['key'],orientation=p['orientation'],stand=stand,pick=pick,nominal=station,
                status='axis_review' if pick['decision']=='resolve_180' else pick['decision'],
                note='Nominal and scripted stations are alternatives. Do not overwrite the original route or pick target.')

def main():
    import csv
    from collections import Counter
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True,help='Task JSON or directory of Phase 2 decisions')
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--camera',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    load=lambda path:json.loads(path.read_text())
    model=load(args.model);cal=load(args.camera)
    paths=sorted(args.input.glob('S??-T??.json')) if args.input.is_dir() else [args.input]
    if not paths:raise ValueError('no tasks')
    records=[from_task(load(p),cal,model) for p in paths]
    if args.out is None:
        print(json.dumps(records,indent=2,allow_nan=False));return
    folder=args.out.resolve()
    if folder.parent.stat().st_dev==Path('/').stat().st_dev or args.out.is_symlink():raise ValueError('data disk only')
    folder.mkdir(exist_ok=False)
    for rec in records:
        import re
        if not re.fullmatch('S[0-9]{2}-T[0-9]{2}',rec['task']):raise ValueError('task')
        with (folder/(rec['task']+'.json')).open('x')as f:json.dump(rec,f,indent=2,allow_nan=False)
    with (folder/'tasks.csv').open('x',newline='')as f:
        w=csv.writer(f);w.writerow(['task','track','legacy_decision','status','stand_dx_cm','pick_dx_cm','yaw_error_deg','physical_execution_authorized'])
        for t in records:
            w.writerow([t['task'],t.get('key',''),t['original_decision'],t['status'],
                t.get('stand',{}).get('offset_cm',[''])[0],t.get('pick',{}).get('offset_cm',[''])[0],t.get('pick',{}).get('yaw_error_deg',''),False])
    print('advice',len(records),Counter(x['status']for x in records))
if __name__=='__main__':main()
