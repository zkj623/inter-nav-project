"""Offline docking proposal with explicit gates. No robot or simulator API here.

A sweep result applies only to its pinned input and map. New tasks require new map
verification. A surviving result is still a request for simulation/IK review.
"""
import argparse,hashlib,json,math,csv,sys
from pathlib import Path
import numpy as np
import os
for name in ('LAB','CODE','TR','X'):
    os.environ.setdefault(name,str(Path(__file__).resolve().parents[1]))
from bridge import from_task
def read(p):return json.loads(Path(p).read_text())
def load_rows(f):
    with f.open(newline='')as stream:return {q['task']:q for q in csv.DictReader(stream)}

def task_signature(task):
    # Only the semantic and postural inputs this gate uses, plus the geometry binding.
    q=dict(scene=task['inputs']['scene'],map=task['inputs']['geometry'],id=task["task"],
           guard=task['physical_execution_authorized'],initiative=task['decision'],
           contacts=task['contacts'],stance=task.get('pose_screen'),seed=task.get('seed_guard'))
    return hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def advice(task,model,camera,sweep,signatures):
    v=from_task(task,camera,model)
    tag=v['task']
    preview=dict(task=tag,track=v.get('key'),upstream=task['decision'],
                 physical_execution_authorized=False,scope='Review only. Requires new collision, IK, trajectory, and contact validation.')
    if v['status']=='no_stance':
        return dict(preview,status='no_stance')
    if v['status']in ('reobserve_handles','unsupported_asset'):
        return dict(preview,status=v['status'])
    if v['status']=='axis_review' or v['orientation']!='primary' or v['nominal']['decision']in ('resolve_180','unsupported_yaw'):
        return dict(preview,status='reobserve_yaw',reason='Opposite or unresolved handle assignment. ACT calibration cannot identify 180-degree flips.')
    if v['nominal']['decision']!='review_current':
        return dict(preview,status='not_calibrated')
    nominal=v['nominal']['nominal_base_xy_m']
    p=task['pose_screen']['proposal']
    preview.update(nominal_xy_m=nominal,nominal_yaw_deg=p['base_yaw_deg'],
                   from_approach_m=math.dist(p['stand'],nominal),from_scripted_pick_m=math.dist(p['pick'],nominal),
                   learned_review_at_scripted_pick=v['pick']['decision'],learned_score_at_pick=v['pick'].get('p_request_alignment'),
                   next_checks=['measured pose', 'scene sweep', 'base path', 'fold transition', 'load torque', 'full dynamics'])
    if tag not in sweep or signatures.get(tag)!=task_signature(task):
        return dict(preview,status='new_map_check_required')
    hit=sweep[tag]
    if hit['track']!=v['key'] or math.dist([float(hit['x_m']),float(hit['y_m'])],nominal)>.0001:
        return dict(preview,status='new_map_check_required')
    preview.update(clear_cases=int(hit['n_ok']),min_grid_gap_cm=float(hit['min_grid_distance_cm']))
    if hit['review']!='1':
        return dict(preview,status='hold_for_geometry')
    return dict(preview,status='review_nominal_in_simulation')

def review_one(path,r):
    return advice(read(path),read(r/'fit01/weights.json'),read(r/'data01/camera.json'),
            load_rows(r/'sweep/review.csv'),read(r/'gate/signatures.json'))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input',type=Path,help='single sealed task.json')
    ap.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    args=ap.parse_args()
    print(json.dumps(review_one(args.input,args.results),indent=2,allow_nan=False))
if __name__=='__main__': main()
