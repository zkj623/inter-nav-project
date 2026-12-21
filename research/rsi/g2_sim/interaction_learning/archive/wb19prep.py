from pathlib import Path
import json,copy,hashlib,collections,math,os
import numpy as np,h5py
W=Path.cwd();R=W.parent.parent
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2)
def split(p,s='train'):return [r for r in rd(p/'manifest.json') if r['split']==s]
def ids(x):return [r['id'] for r in x]
def source(t):return Path(rd(W/'evaluation'/t/'protocol.json')['checkpoint']).parent
old=source('old65');new=source('solo');slot=source('slot64');order=source('order90')
a=split(old);s=split(slot);n=split(new);z=split(order)
assert len(a)==len(s)==64 and len(z)==len(n)==90 and ids(z)[:64]==ids(s)
assert set(ids(n))==set(ids(z)) and ids(z[64:])==rd(W/'ab42.json')['extra']
ir=[j for j,r in enumerate(a) if r['xy_yaw'][2]!=0]
ix=[j for j,r in enumerate(a) if r['regime']=='xfar']
assert len(ir)==len(ix)==7 and set(ir+ix)=={j for j,(u,v) in enumerate(zip(a,s)) if u['id']!=v['id']}
assert all(a[j]['regime']=='w' for j in ir)
b=a+z[64:]
c=[s[j] if j in ir else r for j,r in enumerate(a)]
d=[s[j] if j in ix else r for j,r in enumerate(a)]
assert sum(x!=y for x,y in zip(ids(b),ids(z)))==14
assert len(set(ids(b))&set(ids(n)))==76
assert len(set(ids(a))&set(ids(n)))==50
assert len(set(ids(c))&set(ids(a)))==len(set(ids(d))&set(ids(a)))==57
assert all((r['source'],r['cache'])==(u['source'],u['cache']) for r,u in zip(a,s) if r['id']==u['id'])
cases=[r for r in rd(W/'cases.json') if r['asset']=='basket_woven']
assert len(cases)==36 and len(set(ids(cases)))==36
for x in cases:assert sha(R/x['plan']/'basket_woven.json')==x['plan_sha256']
groups={'wb19a':a,'wb19b':b,'wb19c':c,'wb19d':d,'wb19e':n}
assert not any((W/p/t).exists() for p in ['evaluation','datasets','runs'] for t in groups)
allrows={r['id']:r for r in a+n+split(old,'validation')+split(new,'validation')}
data={}
for i,r in allrows.items():
 assert r['task_id']==0 and r['asset']=='basket_woven'
 with h5py.File(r['cache'],'r') as f:
  ph=f['phase'].asstr()[:];lift=int(np.flatnonzero(ph=='lift')[0])
  assert lift>=10 and (ph[lift-10:lift]=='contact_refine').all() and (ph[lift:lift+10]=='lift').all()
  data[i]={k:f[k][:] for k in ['qpos','action']}
  for k,v in data[i].items():assert v.shape==(len(ph),16) and np.isfinite(v).all()
  for k in ['head_front','wrist_left','wrist_right']:assert f[k].shape==(len(ph),224,224,3)
print('CACHES_OK',len(data),flush=True)
sets={};plan={'seed':42,'steps':65000,'batch':4,'chunk':50,'execute':10,'cases':ids(cases),'rot_slots':[i+1 for i in ir],'far_slots':[i+1 for i in ix],'groups':{}}
for tag,rows in groups.items():
 val=split(old if tag=='wb19a' else new,'validation')
 assert len(val)==3 and len(set(ids(rows+val)))==len(rows)+3 and not set(ids(rows+val))&set(ids(cases))
 assert len({r['source'] for r in rows+val})==len(rows)+3
 assert min(math.dist(x['xy_yaw'],y['xy_yaw']) for x in rows+val for y in cases)>0
 st=rd(new/'stats.json')
 for k in ['qpos','action']:
  v=np.concatenate([data[i][k] for i in ids(rows)]).astype(float)
  for suf,arr in [('mean',v.mean(0)),('std',np.maximum(v.std(0),.01))]:
   field=k+'_'+suf
   if tag in ('wb19a','wb19e'):
    orig=rd((old if tag=='wb19a' else new)/'stats.json')[field]
    assert np.allclose(arr,orig,atol=1.e-6),(tag,field,np.max(abs(arr-orig)))
    arr=np.array(orig)
   st['norm_by_asset']['basket_woven'][field]=st[field]=arr.tolist()
 if tag=='wb19e':assert st==rd(new/'stats.json') and rows+val==rd(new/'manifest.json')
 sets[tag]=(rows+val,st)
 plan['groups'][tag]=dict(train=ids(rows),validation=ids(val),cohorts=dict(collections.Counter(x['regime'] for x in rows)),sample='15% approach / 20% contact / 15% lift [-10,10) / 50% all' if tag=='wb19e' else '15% approach / 35% contact / 50% all')
 print(tag,len(rows),plan['groups'][tag]['cohorts'],flush=True)
for tag,(m,st) in sets.items():
 p=W/'datasets'/tag;p.mkdir()
 save(p/'manifest.json',m);save(p/'stats.json',st)
 plan['groups'][tag].update(manifest_sha=sha(p/'manifest.json'),stats_sha=sha(p/'stats.json'))
save(W/'wb19plan.json',plan)
print('READY_FIVE',flush=True)
