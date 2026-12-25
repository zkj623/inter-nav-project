"""One-factor follow-up after the pregrasp error in S04 reverse decreased to 0.1 mm but left outer protection fired."""
from setup_study import *
records=rows(V/'eval/pinch01.csv')
descriptors=[]
for i in sorted(set(int(x['demo'])for x in records)):
    marks={}
    for hand in ('left','right'):
        trials=[r for r in records if int(r['demo'])==i and r['side']==hand and r['gap_rad']!='']
        closest=min(trials,key=lambda r:abs(float(r['gap_rad'])))
        marks[hand]=float(closest['outward_mm'])
        w=float(closest['spacing_mm'])
    descriptors.append(dict(demo=i,width=w,**marks,balanced_mm=w+marks['left']+marks['right']))
assert len(descriptors)==22
median=float(np.median([x['balanced_mm']for x in descriptors]))
table(V/'eval/source_spacing.csv',descriptors)
p=V/'assets/spacing.json'
save(p,dict(rule='Nearest millimeter to median estimated neutral TCP span from 22 source demonstrations',
    static_criterion='Minimum difference of inner vs outer URDF finger angle at first mesh approach within 0.25mm. No dynamics.',
    bound_per_hand_mm=6.,rate_mm_per_target=.4,median_mm=median,floor_mm=round(median),source=sha(V/'eval/pinch01.csv')))
print('target',read(p))
src=(V/'adjust/scripts/serve_track_batched.py').read_text()
code=src.replace('from cross_policy_batched import Controller','from policy_span import Controller')
ast.parse(code)
server=V/'env/serve_span.py'
with server.open('x')as f:f.write(code)
extra=['scripts/'+k+'.py'for k in ['rim_common','rim_edges','binocular','wrist_servo','span_limit','policy_span']]
extra+=['assets/'+k for k in ['rig.npz','arms.json','rim.npz','mask_open.npy','camera_bias.json','raster.so','spacing.json']]
for k in ('bound','guard'):
    bind(k,'track_correct','env/serve_span.py',extra,dict(span_condition=k,wrist='servo'if k=='guard'else'disabled',min_span_mm=round(median)))
a=read(V/'protocol/layouts.json')
order={'a':['bound','guard'],'b':['guard','bound']}
cases=[]
for lane,labels in order.items():
    for i,(tid,k) in enumerate(a['order'][lane]):
        for label in (labels if i%2==0 else labels[::-1]):
            mode=label+'_'+k
            cases.append(dict(lane=lane,task=tid,sign=k,variant=label,x_mm=a['offsets_mm'][k][tid][0],y_mm=a['offsets_mm'][k][tid][1],plan=a['plan'][k][tid],config=sha(V/'protocol'/(mode+'.json'))))
table(V/'protocol/span_cases.csv',cases)
save(V/'protocol/span_study.json',dict(frozen=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    development='Inspired by S04 reverse early loss of opposing finger loads. No new controller fitting on room labels. Confounded development set; do not call it new blind validation.',
    primary='Compare guard to servo with locked wrist, also guard vs head-only bound. Original score and threshold fixed.',
    additional_cases=sha(V/'protocol/span_cases.csv'),source_scan=sha(V/'eval/source_spacing.csv'),order=order,
    supplements=sha(V/'protocol/study.json'),parameters=sha(p)))
