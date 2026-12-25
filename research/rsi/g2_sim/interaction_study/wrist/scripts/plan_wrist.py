"""Record all hypotheses and exclusions before a wrist-corrected trial."""
from vcommon import *
import datetime
l=read(V/'protocol/layouts.json')
order={'a':['base','servo','prior','once'],'b':['prior','once','base','servo']}
sets={k:read(V/'protocol/sets'/(k+'.json'))for k in order['a']}
lines=[]
for lane,methods in order.items():
    for ix,(task,sign)in enumerate(l['order'][lane]):
        for method in (methods if ix%2==0 else methods[::-1]):
            lines.append(dict(lane=lane,task=task,sign=sign,variant=method,x_mm=l['offsets_mm'][sign][task][0],
                y_mm=l['offsets_mm'][sign][task][1],plan=l['plan'][sign][task],config=sets[method]['protocols'][method+'_'+sign]))
assert len(lines)==32 and len({(x['task'],x['sign'],x['variant'])for x in lines})==32
for x in lines:assert sha(V/'protocol'/(x['variant']+'_'+x['sign']+'.json'))==x['config']
existing=[x.parent.name for x in (V/'runs').glob('*/request.json')]
assert all(j.startswith(('base_','prior_'))for j in existing)
table(V/'protocol/cases.csv',lines)
save(V/'protocol/study.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    cases=sha(V/'protocol/cases.csv'),layout=sha(V/'protocol/layouts.json'),frozen=sets,already_started=existing,
    order=order,primary='servo vs base: strict paired success and count of left outer contact violations (untouched 2.500 mm bound)',
    secondary='once vs base, servo vs once and comparisons to prior; full 80s, terminal, first bilateral center error, preclosure pose error, arm tracking and nonhand contacts',
    unit='first scorable simulation per condition and layout; 4 rooms x two directions reused from previous development. No claim of independent 8-room validation.',
    exclusions='GPU or startup failure with no control kept separately. Controller failure or physics interruption explicitly retained. Never replace a scorable failure.',
    inputs='RGB triplet and measured qpos at each query. Servo can read only RGB wrists, estimated head anchor, current q and calibration. Contact and object state scoring only.',
    assumptions='Fixed base, known upright basket type and approximate height, same camera intrinsics and yaw as reference, 20Hz targets from ACT blocks of 50, execute first 10.',
    no_room_training=True))
print(sha(V/'protocol/study.json'))
