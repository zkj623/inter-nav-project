from expand import *
from collections import Counter
import bk_staged as st
def load(tid,seed='',orient='primary'):
 suffix=next(p.name[6:]for p in sorted(R.glob('bkpath'+tid[:3]+'*')) if 'cpu' not in p.name)
 paths=R/('bkpath'+suffix);obs=R/('bkid'+suffix)
 main=read(paths/'summary.json')
 req,instances,base,wall,mesh,pose=unpack(obs,main['policy'])
 fid='robust/'+tid+'.json';label=read(paths/fid)
 task=next(x for x in req['tasks']if x['id']==tid)
 s=scene(req,instances,base,mesh);g=s.origin
 eng=Transfer(tid[:3],s,instances['tracks'])
 key=(label['sets']['guard'] or label['sets']['nominal'])[0][0]
 tr=instances['tracks'][key];theta=tr['yaw'];c=np.array(tr['xy'])
 j=next(i for i,x in enumerate(s.items)if x.key==key)
 occ,free=eng.context((),j)
 a=s.cell(task['start_position_m']);goal=s.cell(task['goal_position_m'])
 M=rotate(dict(np.load(R/'bkseed02/envelope.npz'))['rest'],math.degrees(task['start_yaw_rad']))
 D=[ndi.distance_transform_edt(~v)*.03 for v in eng.layers]
 blocked=s.base['blocked']
 close=ndi.distance_transform_edt(~(eng.layers[0]|blocked))*.03<=.36
 baseplus=s.base['nominal']&~close
 for k in range(len(s.items)):
  if k!=j:baseplus&=~s.masks[k][0]['nominal']
 def eq(m):
  ar=component(m,a)
  return [int(m[a]),int(m[goal]),int(ar[goal]),int(ar.sum())]
 print('DIAG',tid,'F',eq(free),'L',eq(baseplus),'M',eq(baseplus&~dilated(occ,M)),'D',[[round(d[c],2)for d in D]for c in [a,goal]],'I',overlap(occ,M,a),'key',key,flush=True)
 free=baseplus
 if seed:
  folder=next((APP/'seeds').glob(seed+'*'));bank,skill=loadseed(folder.name)
 else:
  bank=dict(np.load(R/'bkseed02/envelope.npz'));skill=read(B/'basket_test/grasp_seed.json')['plan']
 hd=head(theta-skill['object_yaw_deg']+(180 if orient[0]=='o' else 0))
 return (s,g,task,occ,free,bank,skill,2),tr,hd,orient
if __name__=='__main__':
 setup()
 for q in sys.argv[1:]:load(q)
