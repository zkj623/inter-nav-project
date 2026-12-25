"""First three seconds of measured load. Does not alter grading or extrapolate past a stop."""
from vcommon import *
from collections import defaultdict
def run(folder):
    trials=rows(folder/'trials.csv')
    streams=defaultdict(list)
    for r in rows(folder/'physics.csv'):
        v=[float(r[n])for n in ['L_inner_N','L_outer_N','R_inner_N','R_outer_N']]
        streams[r['job']].append([float(r['t']),*v])
    detail=[]
    for a in trials:
        x=np.array(streams[a['job']])
        start=np.flatnonzero(x[:,1:].max(1)>=.5)
        i=int(start[0])if len(start)else len(x)
        z=x[i:i+30]
        if len(z)>1:assert np.max(abs(np.diff(z[:,0])-.1))<.001
        load=z[:,1:]>=.5
        left=(load[:,1]&~load[:,0])
        right=(load[:,3]&~load[:,2])
        record=dict(job=a['job'],method=a['method'],task=a['task'],direction=a['direction'],
                    initial_load_s=float(z[0,0])if len(z)else'',observed=len(z),window_complete=int(len(z)==30),
                    left_outer_only_samples=left.sum(),both_left_samples=load[:,:2].all(1).sum(),right_outer_only_samples=right.sum(),
                    both_right_samples=load[:,2:].all(1).sum(),all_four_samples=load.all(1).sum(),
                    left_outer_peak_N=np.max(z[:,2])if len(z)else'',max_observed_outer_mm=a['left_surface_mm'],
                    strict=a['strict'],trigger=a['affected_left_outer'])
        detail.append(record)
    table(folder/'first_load.csv',detail)
    summary=[]
    for method in dict.fromkeys(t['method']for t in trials):
        sub=[x for x in detail if x['method']==method and x['window_complete']]
        summary.append(dict(method=method,n_full=len(sub),all_n=8,
            mean_outer_only_samples=np.mean([x['left_outer_only_samples']for x in sub])if sub else'',
            mean_four_samples=np.mean([x['all_four_samples']for x in sub])if sub else'',
            mean_left_outer_peak_N=np.mean([x['left_outer_peak_N']for x in sub])if sub else''))
        print(summary[-1],flush=True)
    table(folder/'first_load_by_method.csv',summary)
if __name__=='__main__':run(V/'eval'/sys.argv[1])
