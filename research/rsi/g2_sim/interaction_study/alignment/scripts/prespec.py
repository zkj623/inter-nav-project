"""Lock an experiment before any prospective test simulation. No labels read for new placements."""
from pathlib import Path
import sys,os,math,hashlib,datetime
from dataset import read,save,sha,table,rows,L,C,X,TR,RECORDS,TARGET,MODELS
import numpy as np
def main():
    root=L/'results/protocol'
    root.mkdir(exist_ok=False)
    raw=read(L/'results/data01/matrix.json')
    old=list(raw['x_label_cm'])
    for name in MODELS:
        trained=read(X/'runs'/name/'manifest.json')
        for r in trained:
            if r['asset']==TARGET: old.append(r['xy_yaw'][:2])
    old=np.array(old)
    gen=np.random.default_rng(20261224)
    reference=next(t for t in read(X/'cases.json') if t['id']=='xy17_w_002')
    src=TR/reference['plan']/'basket_woven.json'
    assert sha(src)==reference['plan_sha256']
    template=read(src)
    assert len(template['plans'])==1 and reference['candidate']==0
    q=template['plans'][0];xyz=q['collection_placement']['original_object_position_m']
    assert np.allclose(xyz,[.6224804993192541,0.,.002]) and q['object_yaw_deg']==90
    assert q['support_height_m']==0
    for t in read(X/'cases.json'):
        if t['asset']!=TARGET:continue
        p=read(TR/t['plan']/'basket_woven.json')['plans'][t['candidate']]
        for key in ('q_start','q_prepare','base_pose','q_default','tcp','support_height_m','object_yaw_deg'):
            assert p[key]==q[key]
    cases=[]
    for batch in range(8):
        for name,lo,hi in [('near',-3.8,1.8),('middle',1.8,5.5),('far',5.5,9.4)]:
            for _ in range(10000):
                u=np.array([gen.uniform(lo,hi),gen.uniform(-3.8,3.8)])
                gap=np.min(np.linalg.norm(u-old,axis=1))
                if gap<.20 or any(np.linalg.norm(u-xx['start_cm'])<.50 for xx in cases):continue
                break
            else:raise RuntimeError('could not choose a separated pose')
            cases.append(dict(id='u%02d'%(1+len(cases)),stratum=name,block=batch,
                              start_cm=u,nearest_previous_cm=gap,
                              error_cm=gen.uniform(-.4,.4,size=2)))
    table(root/'starts.csv',[dict(id=x['id'],stratum=x['stratum'],block=x['block'],x_cm=x['start_cm'][0],y_cm=x['start_cm'][1],
          distance_to_old_cm=x['nearest_previous_cm'],error_x=x['error_cm'][0],error_y=x['error_cm'][1])for x in cases])
    save(root/'template.json',template)
    spec=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      seed=20261224,group='paired direct and recentered ACT',n=24,cases=cases,template=reference,
      origin=xyz,max_adjust_cm=10.,servo_error='uniform per axis [-4,4] mm, pre-drawn at design',
      endpoint='upstream complete_success',secondary='strict AND complete, plus utility=complete-.10*align-.01*translation_cm',
      primary='grpo versus frozen direct on same 24 starts; two-sided exact paired sign test; paired bootstrap 95% CI',
      alternatives='always recenter, radial >=5cm, forward >=5cm, ridge and no-std RLOO. Exploratory.',
      guard='recenter = remove observed displacement clipped at 10 cm, no action under 1 cm for learned heads. Always-align evaluates the unconditional paired intervention regardless of recommendation.',
      note='fixed-base terminal pose substitution, no base travel, Yaw fixed, no physical execution, no assets written back, poses separated from 36 evaluations and demonstrations; equal difficulty strata, not random GRScenes distribution',
      model='wb19c',policy_sha=raw['weight_sha']['wb19c'],
      hashes={k:sha(L/k)for k in ('scripts/dataset.py','scripts/align.py','scripts/train.py','scripts/grpo.py','scripts/score.py','scripts/prespec.py','results/data01/camera.json','results/data01/matrix.json','results/fit01/weights.json','results/protocol/template.json','results/protocol/starts.csv')})
    save(root/'protocol.json',spec)
    print('FROZEN',sha(root/'protocol.json'),len(cases),min(q['nearest_previous_cm']for q in cases))
if __name__=='__main__':main()
