import collections, json, sys
from pathlib import Path
p=Path(sys.argv[1])
counts=collections.Counter()
first={}
peak={}
last={}
for e in json.load(open(p/'contacts.json')):
 pair=tuple(x.replace('/World/Objects/','').replace('/robot/','') for x in (e['actor0'],e['actor1']))
 for pt in e['points']:
  imp=sum(v*v for v in pt['impulse'])**.5
  if imp<=.001 or (abs(pt['normal'][2])>.7 and pt['position'][2]<.08):continue
  counts[pair]+=1
  first.setdefault(pair,e['step'])
  last[pair]=e['step']
  peak[pair]=max(imp,peak.get(pair,0))
rows=[dict(pair=list(k),points=counts[k],start=first[k],end=last[k],peak_ns=peak[k]) for k in counts]
(p/'contact-summary.json').write_text(json.dumps(rows,indent=2))
for r in rows[:8]:print([x[-44:] for x in r['pair']],r['points'],r['start'],r['end'],round(r['peak_ns'],3))
