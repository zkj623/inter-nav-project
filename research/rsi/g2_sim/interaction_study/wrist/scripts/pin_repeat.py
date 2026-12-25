"""Keep all hyperparameters and scoring rules unchanged. Explicitly separate repetitions."""
from vcommon import *
import datetime
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
assert not any((V/'runs').glob('*2_?_s??t??_*'))
primary=rows(V/'protocol/cases.csv');modes=['once','servo']
assert len(primary)==32
assert sum(x['variant']in modes for x in primary)==16
assert all((V/'runs'/x).is_dir()for x in ['servo_r_s04t07_1','once_r_s04t07_1'])
for method in modes:
    orig=read(V/'protocol/sets'/(method+'.json'))
    tag=method+'2'
    hashes={}
    for suffix in ('f','r'):
        m=method+'_'+suffix;p=V/'protocol'/(m+'.json')
        assert sha(p)==orig['protocols'][m]
        old=read(p)
        assert all(sha(V/f)==h for f,h in old['files'].items())
        new=tag+'_'+suffix
        out=V/'protocol'/(new+'.json')
        save(out,dict(old,name=new));hashes[new]=sha(out)
    save(V/'protocol/sets'/(tag+'.json'),dict(tag=tag,parent=method,protocols=hashes,frozen_utc=now,layout=orig['layout']))
rep=[]
for oldrow in reversed(primary):
    m=oldrow['variant']
    if m not in modes:continue
    mod=m+'2_'+oldrow['sign']
    rep.append(dict(oldrow,lane=('b'if oldrow['lane']=='a'else'a'),variant=m+'2',parent=m,
                config=sha(V/'protocol'/(mod+'.json'))))
assert len(rep)==16
for item in rep:
    ref=[x['variant']for x in primary if x['task']==item['task']and x['sign']==item['sign']and x['variant']in modes]
    rpt=[x['parent']for x in rep if x['task']==item['task']and x['sign']==item['sign']]
    assert ref==rpt[::-1]
table(V/'protocol/repeat_cases.csv',rep)
save(V/'protocol/repeat_study.json',dict(frozen_utc=now,parent=sha(V/'protocol/study.json'),cases=sha(V/'protocol/repeat_cases.csv'),
    queue=sha(V/'scripts/repeat_lane.py'),upstream=sha(V/'scripts/wrist_queue.py'),scoring=sha(V/'scripts/score_pinned.py'),
    reason='Initial results for the two wrist controllers differ on S04 reverse. Repeat both across every room/side, without selecting failures for retries.',
    selection='Planned after the two original wrist arms completed. Fixed source, algorithms, estimates and score. Lane and within-pair order reversed.',
    experimental_unit='same four rooms and 8 paired positions. These are not 16 new independent placements. Original outcomes stay on the main table.'))
print('frozen',len(rep),sha(V/'protocol/repeat_study.json'))
