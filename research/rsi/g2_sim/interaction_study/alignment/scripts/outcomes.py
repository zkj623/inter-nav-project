"""Secondary diagnostics: contact failures, cost tradeoffs, and task integration."""
import math,sys,os,collections,json
from pathlib import Path
import numpy as np
from dataset import read,save,table,sha,L,rows
from history import reduce_one

R=L/'results'
def trajectories(folder):
    cases=rows(R/'final/physics.csv')
    d=[]
    for r in cases:
        trial=R/r['job']
        z=read(trial/'summary.json');t=trial/'trials'/z['trial']
        info=reduce_one(t,z)
        assert info['calls']==int(r['calls'])and info['runner_sha']==z['runner']
        d.append(dict(pose=r['id'],condition=r['condition'],success=int(r['success']),**info))
    table(folder/'contact_audit.csv',d)
    def profile(a):
        return dict(n=len(a),first_touch=sum(x['reach_contact']is not None for x in a),
                    bilateral=sum(x['reach_bilateral']is not None for x in a),
                    four=sum(x['reach_four']is not None for x in a),
                    lifted=sum(x['lift_15']is not None for x in a),
                    peak_median_m=float(np.median([x['lift_peak_m']for x in a]))if a else None,
                    failure_counts=collections.Counter(x['failure']or'none'for x in a))
    return {k:profile([x for x in d if x['condition']==k])for k in ('direct','center')}|dict(
        failed_direct=profile([x for x in d if x['condition']=='direct' and not x['success']]))
def sensitivity(folder):
    methods=rows(R/'final/methods.csv')
    pairs=rows(R/'final/pairs.csv')
    g=next(x for x in methods if x['name']=='grpo')
    a=next(x for x in methods if x['name']=='align_all')
    rows_=[]
    for fixed in (0.,.05,.10,.20,.30,.40,.50,.60,.80,1.):
        for linear in (0.,.01,.02):
            d=dict(fixed=fixed,per_cm=linear)
            for key in ('direct','grpo','forward5','distance5','align_all','rloo','ridge'):
                d[key]=np.mean([int(t[key+'_success'])-int(t[key+'_move'])*(fixed+linear*float(t['shift_cm']))for t in pairs])
            rows_.append(d)
    table(folder/'costs.csv',rows_)
    out=dict(primary_same_as_forward5=sum(t['grpo_move']==t['forward5_move'] for t in pairs),
             primary_same_as_distance5=sum(t['grpo_move']==t['distance5_move'] for t in pairs))
    for key in ('direct','grpo','align_all','rloo','ridge'):
        move=np.array([int(t[key+'_move']) for t in pairs])
        base=np.array([int(t['baseline'])for t in pairs])
        alt=np.array([int(t['recenter'])for t in pairs])
        out[key]=dict(selected=int(move.sum()),kept_failed=int(((move==0)&(base==0)).sum()),
                    moved_from_success=int(((move==1)&(base==1)).sum()),
                    recoverable_misses=int(((move==0)&(base==0)&(alt==1)).sum()),
                    added_success=int(((move==1)&(base==0)&(alt==1)).sum()))
    for tag,b in [('grpo',g),('direct',next(x for x in methods if x['name']=='direct'))]:
        delta=(int(a['completed'])-int(b['completed']))/len(pairs)
        shift=float(a['cm_per_task'])-float(b['cm_per_task'])
        more=(int(a['moves'])-int(b['moves']))/len(pairs)
        out['break_even_vs_'+tag]=(delta-.01*shift)/more if more else None
    return out
def main():
    out=R/'analysis'
    out.mkdir(exist_ok=False)
    contact=trajectories(out)
    costs=sensitivity(out)
    print('contact',contact)
    print('costs',costs)
    save(out/'summary.json',dict(contact=contact,costs=costs))
if __name__=='__main__':main()
