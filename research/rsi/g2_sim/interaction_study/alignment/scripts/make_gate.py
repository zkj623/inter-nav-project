from dataset import read,save,table,L,rows
from review import task_signature,review_one
from pathlib import Path
from collections import Counter
import os,copy
root=Path(os.environ['PRE'])/'results/bcpt07/all/tasks'
r=L/'results'
dest=r/'gate'
files=sorted(root.glob('S??-T??.json'))
assert len(files)==70
save(dest/'signatures.json',{t['task']:task_signature(t) for t in map(read,files)})
items=[]
for p in files:
 v=review_one(p,r)
 assert v['physical_execution_authorized'] is False
 save(dest/'tasks'/p.name,v)
 items.append(dict(task=v['task'],track=v.get('track'),status=v['status'],cases_ok=v.get('clear_cases'),decision=v['upstream'],x=v.get('nominal_xy_m',[None,None])[0],y=v.get('nominal_xy_m',[None,None])[1],yaw=v.get('nominal_yaw_deg'),physical_execution_authorized=0))
table(dest/'gate.csv',items)
print('final advisory',Counter(x['status']for x in items))
for x in items:
 if x['task']in ('S01-T08','S01-T06'):print(x)
from review import advice,load_rows
a=read(root/'S01-T08.json')
a['inputs']['geometry']='not-the-frozen-grid'
z=advice(a,read(r/'fit01/weights.json'),read(r/'data01/camera.json'),load_rows(r/'sweep/review.csv'),read(dest/'signatures.json'))
assert z['status']=='new_map_check_required'
print('changed-map test',z['status'])
