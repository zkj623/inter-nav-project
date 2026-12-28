from precise import *
from reasons import load
from functools import lru_cache
def startcheck(x):
 ctx,tr,hd,ori=x
 s,g,t,occ,free,bank0,skill,extra=ctx
 sid=t['id'][:3];pt=np.array(t['start_position_m'][:2]);a=s.cell(pt);h=math.degrees(t['start_yaw_rad'])
 assert free[a] and s.base['nominal'][a]
 first=rotate(bank0['rest'],h)
 coarse=free&~dilated(occ,first)
 # Dynamic no-go margins and unmodelled mapped wall mass always conservatively retained.
 for it in s.items:
  e=masks(it.yaw,[first],1,0.)[0]
  coarse=stamp(coarse,e,g,it.xy)
  assert stamp(free,e,g,it.xy)[a]
 with np.load(R/'v1bands01'/sid/'four.npz')as f:
  other=s.base['blocked']&~f['obstacle_bands'].any(0)
 assert not any(overlap(np.broadcast_to(other,occ.shape),first,a))
 assert not coarse[a] and sum(overlap(occ,first,a))<=2
 # An exact check of the known start transform, followed by a single
 # translation to enter the original conservative map. No other cells
 # are added or changed. Backtracking through the initial cell is excluded.
 z=localmesh(sid,pt,.92)
 vf=measure(z,pt,h)
 print('INITIAL',vf,flush=True)
 m0=vf[0][0]
 assert m0>.005
 routes=[]
 for direction in [[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]:
  goal=pt+np.array(direction)*.06
  cells=line(g,pt,goal-pt)
  if not all(coarse[c] or c==a for c in cells):continue
  end=measure(z,goal,h)
  if end[0][0]<=.03:continue
  routes.append((end[0][0],goal))
 for d,dest in sorted(routes,key=lambda r:-r[0]):
  # Surface-distance is 1-Lipschitz in the translation. Subtract 0.5mm
  # between samples and 0.01mm for the numeric rounding of readings.
  vals=[measure(z,p,h)[0][0] for p in np.linspace(pt,dest,61)]
  minimum=min(vals)-.00051
  if minimum<.005 or not all(v>=m0-.00001 for v in vals):continue
  print('START',dest,minimum,vals[-1],flush=True)
  return dest,dict(scene=sid,static=sha(V/sid/'physics_only.usdc'),kernel=sha(APP/'precise.py'),code=sha(Path(__file__)),from_xy=pt.tolist(),to_xy=dest.tolist(),heading_deg=h,step_m=.001,checked_links=39,lower_bound_m=minimum,clearance_m=vals)
 raise ValueError('no monotonic departure')
if __name__=='__main__':
 import startstaged
 setup()
 for tid in sys.argv[1:]:
  x=load(tid);dest,proof=startcheck(x)
  out=APP/'starter'/tid;out.mkdir(exist_ok=True,parents=True)
  if not (out/'entry.json').exists():emit(out/'entry.json',proof)
  for prefix,tag in [('', 'primary'),('','opposite_hypothesis'),('yp5wp0xp582lm60o16','primary'),('yp5wp0xp582lm60o16','opposite_hypothesis')]:
   diag,res=startstaged.try_one(*load(tid,prefix,tag),dest,proof)
   print(prefix,tag,diag,flush=True)
   if res:
    plan,layers=res
    np.savez_compressed(out/'layers.npz',**layers);emit(out/'plan.json',plan)
    seed=next((APP/'seeds').glob(prefix+'*')).name if prefix else 'bkseed02'
    emit(out/'summary.json',dict(diag=diag,seed=seed,orientation=tag,code=sha(Path(startstaged.__file__)),entry=sha(out/'entry.json')))
    print('PASS',tid,seed,tag,flush=True)
    break
