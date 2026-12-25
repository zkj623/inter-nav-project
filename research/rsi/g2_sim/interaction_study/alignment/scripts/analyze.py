"""Build auditable prospective summaries, with optional replay of each recorded trace."""
from pathlib import Path
import os,sys,json,csv,hashlib,itertools,collections,math
import numpy as np
from dataset import read,save,table,sha,L,metrics
from probe import verify,make_decision,base_frame,result_ok,P
from score import score
from secondary import crossfit
R=L/'results'

def paired(baseline,new,groups):
    diff=np.asarray(new,dtype=float)-baseline
    n=len(diff)
    gains=sum(diff>0);losses=sum(diff<0)
    num=gains+losses
    exact=min(1.,float(2*sum(math.comb(int(num),k) for k in range(int(min(gains,losses))+1))/(2**int(num))))
    rand=np.random.default_rng(20261224)
    sampled=[rand.choice(np.flatnonzero(groups==g),size=(20000,int(sum(groups==g))),replace=True)for g in np.unique(groups)]
    ci=np.quantile(diff[np.column_stack(sampled)].mean(axis=1),[.025,.975])
    return dict(delta=float(diff.mean()),gain=int(gains),loss=int(losses),p=exact,lo=ci[0],hi=ci[1])

def audit_trial(job,spec,case,kind,decision,deep):
    folder=R/job
    r=result_ok(folder)
    e=r['episode']
    assert e['id']==case['id']+'_'+kind
    assert r['policy']=='wb19c' and r['sha256']==spec['policy_sha']
    assert r['runner']==sha(Path(os.environ['X'])/'lite/policy_basket_woven_trial.py')
    assert r['scorer']==sha(L/'scripts/score.py')
    assert e['duration']==80 and e['candidate']==0 and e['asset']=='basket_woven'
    assert e['plan_sha256']==sha(folder/'init/basket_woven.json')
    assert read(folder/'request.json')['protocol']==P
    point=np.array(case['start_cm'])
    if kind=='center':point=point-np.array(decision['ask_shift_cm'])+case['error_cm']
    assert np.allclose(point,e['xy_yaw'][:2],atol=1e-9)
    p=read(folder/'init/basket_woven.json')['plans'][0]
    assert np.allclose((np.array(p['object_position'][:2])-spec['origin'][:2])*100.,point,atol=1e-9)
    template=read(R/'protocol/template.json')['plans'][0]
    assert all(p[k]==t for k,t in template.items()if k not in ['object_position','collection_placement'])
    t=folder/'trials'/r['trial']
    a=read(t/'result.json');v=a['policy_evaluation']
    assert a['source_sha256']==r['runner'] and a['robot_fixed_to_world'] and a['object_attachment']==False
    assert a['plan']['object_position']==p['object_position']
    assert v['sha256']==r['sha256'] and v['execute_steps']==10
    assert [x['frame'] for x in v['inference_calls']]==list(range(0,r['policy_calls']*10,10))
    if r['complete_success']:assert r['policy_calls']==160 and not r['truncated'] and not r['nonhand_collision']
    if deep:
        rebuilt=score(t,e,r['sha256'])
        assert all(rebuilt[k]==r[k]for k in rebuilt)
    return dict(id=case['id'],condition=kind,job=job,gpu=r['gpu'],x_cm=point[0],y_cm=point[1],
                success=int(r['complete_success']),strict=int(r['complete_success']and r['strict_3s_hold']),
                end_hold=int(r['harness_success']),unsafe=int(r['nonhand_collision']),truncated=int(r['truncated']),
                max_lift_m=r['max_lift_m'],first_hold_end_s=r['first_hold_end_s'],failure=r['failure']or'',
                calls=r['policy_calls'],seconds=r['wall_s'],sha_summary=sha(folder/'summary.json'),
                sha_result=sha(t/'result.json'),sha_samples=sha(t/'samples.json')if deep else None)
def report(out,deep=False,partial=False):
    spec=verify()
    trials=[];decision_table=[]
    for c in spec['cases']:
        f=R/'pairs'/(c['id']+'.json')
        if not f.is_file()and partial:continue
        pair=read(f)
        assert pair['spec']==P and pair['id']==c['id']
        p=R/'decisions'/(c['id']+'.json')
        assert sha(p)==pair['decision']
        decision=make_decision(pair['direct'],p)
        assert decision['actions']==pair['actions']
        assert pair['primary']==pair['center'if decision['actions']['grpo']else 'direct']
        for kind in ['direct','center']:
            result=audit_trial(pair[kind],spec,c,kind,decision,deep)
            assert result['sha_summary']==pair[kind+'_sha']
            trials.append(result)
        a,b=trials[-2:]
        decision_table.append(dict(id=c['id'],stratum=c['stratum'],block=c['block'],
            x_cm=c['start_cm'][0],y_cm=c['start_cm'][1],est_x_cm=decision['estimated_cm'][0],est_y_cm=decision['estimated_cm'][1],
            error_mm=10.*math.dist(c['start_cm'],decision['estimated_cm']),nominal_after_mm=10.*math.hypot(b['x_cm'],b['y_cm']),
            ask_x=decision['ask_shift_cm'][0],ask_y=decision['ask_shift_cm'][1],shift_cm=decision['length_cm'],
            cost=decision['move_cost'],p_grpo=decision['p_grpo'],p_rloo=decision['p_rloo'],
            baseline=a['success'],recenter=b['success'],direct_reason=a['failure'],center_reason=b['failure'],
            **{k+'_move':int(val) for k,val in decision['actions'].items()}))
    n=len(decision_table)
    assert n>0
    if not partial:assert n==24 and len(trials)==48
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    table(out/'physics.csv',trials)
    y=np.array([[t['success']for t in trials[i:i+2]]for i in range(0,2*n,2)])
    groups=np.asarray([t['stratum']for t in decision_table])
    blocks=np.asarray([t['block']for t in decision_table])
    x=np.asarray([[t['est_x_cm'],t['est_y_cm']]for t in decision_table])
    costs=np.array([t['cost']for t in decision_table])
    dist=np.array([t['shift_cm']for t in decision_table])
    adj=y.astype(float);adj[:,1]-=costs
    decisions={k[:-5]:np.array([int(t[k])for t in decision_table])for k in decision_table[0]if k.endswith('_move')}
    if n==24:
        extra=crossfit(x,adj,blocks)
        decisions.update({k:v.astype(int)for k,v in extra.items()})
    decisions['oracle']=adj.argmax(1)
    outrows=[];strata=[]
    for name,deliver in decisions.items():
        ids=np.arange(n);hit=y[ids,deliver];util=adj[ids,deliver]
        t0=paired(y[:,0],hit,groups)
        gain=paired(y[:,0],util,groups)
        selected=[trials[2*i+j]for i,j in enumerate(deliver)]
        avg=dict(name=name,n=n,completed=int(hit.sum()),both=int(sum(t['strict']for t in selected)),
                 final_hold=int(sum(t['end_hold']for t in selected)),
                 moves=int(deliver.sum()),cm_per_task=float((dist*deliver).mean()),
                 utility=float(util.mean()),extra_contact=int(sum(t['unsafe']for t in selected)),
                 mean_calls=float(np.mean([q['calls']for q in selected])),**t0,utility_low=gain['lo'],utility_high=gain['hi'])
        outrows.append(avg)
        for t,move,h in zip(decision_table,deliver,hit):
            t[name+'_move']=int(move);t[name+'_success']=int(h)
        for g in ['near','middle','far']:
            mask=groups==g
            if mask.any():
                strata.append(dict(name=name,stratum=g,n=int(mask.sum()),moves=int(deliver[mask].sum()),
                   hits=int(hit[mask].sum()),utility=util[mask].mean()))
    table(out/'pairs.csv',decision_table)
    table(out/'methods.csv',outrows)
    table(out/'strata.csv',strata)
    cam=metrics(np.array([[t['x_cm'],t['y_cm']]for t in decision_table]),x)
    save(out/'summary.json',dict(protocol=P,scored_pairs=n,deep=deep,primary='grpo',camera=cam,results=outrows,
        strata=strata,notes='20k within-stratum paired bootstrap; exact two-sided McNemar sign test applies only to binary success. po_* is secondary leave-one-block-out. Oracle uses outcomes.'))
    for t in outrows:print(t['name'],t['completed'],t['moves'],'utility',round(t['utility'],4),
                        'strict',t['both'],'wins',t['gain'],'losses',t['loss'],'p',round(t['p'],3))
    print('mean RGB error mm',cam['mean_mm'])
if __name__=='__main__':
    report(Path(sys.argv[1]),'--deep'in sys.argv,'--partial'in sys.argv)
