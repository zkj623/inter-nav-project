"""Search the same 4-layer transfer with one immutable IK family per trial."""
from bk_staged import *
import shutil,json,re,traceback
APP=ROOT/'agents/approach'
def check(seed,fk):
 info=read(seed/'summary.json')
 assert info['commit']==C and info['source_seed']==sha(R/'bkseed02/motion.json')
 assert info['origin']==sha(B/'basket_test/grasp_seed.json')
 assert all(sha(seed/name)==h for name,h in info['files'].items())
 assert info['max_ik_error_mm']<1 and not info['physical_execution_authorized']
 assert all(not x['self_samples'] and x['limit_excess']<1e-5 and x['arm_fraction']<1 for x in info['phases'])
 fk=read(fk)
 assert fk['commit']==C and fk['seed']==info['files']['motion.json'] and fk['mesh']==sha(MODEL/'object_assets/basket_woven.npz')
 assert not any(r['other'] for r in fk['profile'])
 assert all(r['min_other_mm']>=10. for r in fk['profile'] if r['phase'] in ('lean','unfold'))
 assert any(z['phase']=='close' and z['both'] for z in fk['profile'])
 return info
def load(src,paths,tid):
 main=read(paths/'summary.json');assert main['source_hash']==sha(src/'summary.json') and main['scene']==tid[:3]
 req,obs,base,wall,mesh,pose=unpack(src,main['policy'])
 assert pose and sha(pose)==main['obs'] and obs['complete']
 fid='robust/'+tid+'.json';assert sha(paths/fid)==main['decisions'][fid]
 t=next(x for x in req['tasks']if x['id']==tid)
 groups=read(paths/fid)['sets']['guard']
 assert groups and len(groups[0])==1
 key=groups[0][0]
 setup();s=scene(req,obs,base,mesh);eng=Transfer(tid[:3],s,obs['tracks'])
 tr=obs['tracks'][key];j=next(i for i,z in enumerate(s.items)if z.key==key)
 assert tr['pair_spread_mm']<=20 and tr['status']!='rescan'
 occ,free=eng.context((),j)
 return (s,s.origin,t,occ,free),tr,pose,main
def bind(dst,seed,fk,pose,main,case,rep):
 info=check(seed,fk)
 plan,layers=case
 assert not dst.exists()
 dst.mkdir()
 for name in ('summary.json','motion.json','envelope.npz','skill.json'):shutil.copyfile(seed/name,dst/('seed.json' if name=='summary.json' else name))
 shutil.copyfile(fk,dst/'fk.json')
 np.savez_compressed(dst/'layers.npz',**layers)
 plan.update(release=C,code=sha(ROOT/'scripts/bk_staged.py'),selector=sha(Path(__file__)),estimate=sha(pose),source=str(pose.relative_to(R)),decision=main['decisions']['robust/'+plan['task']+'.json'],motion=info['files']['motion.json'],grid=sha(dst/'layers.npz'),view_count=main['frames'],triangle_screen=sha(dst/'fk.json'),seed_name=seed.name,scope='IK family selection from fitted object track. Joint torque, self contact, dual-handle contact and four-band clearance screened. Simulation only.')
 emit(dst/'plan.json',plan)
 emit(dst/'summary.json',dict(chosen=sha(dst/'plan.json'),report=rep,seed=sha(dst/'seed.json'),skill=sha(dst/'skill.json'),physical_execution_authorized=False))
def solve(inp,tid,variant,dst,side,extra=2):
 src=R/('obs'+inp if inp.startswith('s') else 'bkid'+inp)
 paths=R/('paths'+inp if inp.startswith('s') else 'bkpath'+inp)
 ctx,tr,pose,main=load(src,paths,tid)
 seed=APP/'seeds'/variant
 bank=dict(np.load(seed/'envelope.npz'));skill=read(seed/'skill.json')
 flip=0 if side=='p' else 180
 fk=seed/'fk.json' if not flip else APP/'inverse'/variant/'check.json'
 info=check(seed,fk)
 assert all(abs(head(r['angle']-skill['object_yaw_deg']-flip))<.01 for r in read(fk)['profile'])
 hd=head(tr['yaw']-skill['object_yaw_deg']+flip)
 result,case=try_one((*ctx,bank,skill,extra),tr,hd,'opposite_hypothesis' if flip else 'primary')
 if not case:print('BLOCK',inp,tid,variant,side,result);return
 bind(R/dst,seed,fk,pose,main,case,result)
 print('READY',inp,tid,dst,variant,side,round(hd,3),result['tested'],result['exits'],flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  try:
   tag,variant,side=arg.split(':')
   c=read(ROOT/'logs'/(tag+'.json'))
   solve(tag,c['task'],variant,'bkstagef'+tag,side)
  except Exception:traceback.print_exc()

