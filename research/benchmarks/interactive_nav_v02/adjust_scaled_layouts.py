import sys,json,copy,traceback,argparse
from pathlib import Path
import numpy as np
import upgrade_connectivity as uc
uc.R=.03
import design_scaled_layout as dl
from diversify_tasks_adjusted import sample
ap=argparse.ArgumentParser()
ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--objects',type=Path,required=True)
a=ap.parse_args();SRC=a.source;OUT=a.out;ASSETS=a.objects
assert OUT.resolve()!=SRC.resolve()
OUT.mkdir(exist_ok=True)
for ep in sorted(SRC.glob('S*/episodes.json')):
 d=json.loads(ep.read_text());sid=d['id'];dest=OUT/sid;dest.mkdir(exist_ok=True)
 if (dest/'episodes.json').exists():continue
 g=dict(np.load(ep.parent/'evaluation_grid.npz'));kernels={(o['asset_id'],yaw):uc.asset_kernels(ASSETS/(o['asset_id']+'.npz'),yaw) for o in d['objects'] for yaw in (0,90)}
 try:
  if sid!='S02':
   new,report=sample(copy.deepcopy(d),g,kernels,endpoint_clearance_m=.46)
   uc.dump(dest/'episodes.json',new);np.savez_compressed(dest/'evaluation_grid.npz',**g);print(sid,'PRESERVED_LAYOUT_SUCCESS',flush=True);continue
 except Exception as e:print(sid,'preserved',str(e),flush=True)
 fine=dict(floor=g['floor'],obstacle_bands=np.array([g['base_blocked'],g['blocked']&g['floor']]),origin=g['origin'],z=0.)
 try:
  new,gg=dl.design(d,fine,kernels,{o['asset_id']:o['name'] for o in d['objects']},ASSETS)
  uc.dump(dest/'episodes.json',new);np.savez_compressed(dest/'evaluation_grid.npz',**gg);print(sid,'NEW_LAYOUT_SUCCESS',flush=True)
 except Exception:traceback.print_exc()

if len(list(OUT.glob("S*/episodes.json")))!=10:raise RuntimeError("Some scenes still need layout adjustment; inspect the log")
