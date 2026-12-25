"""Independent empty-environment ACT interaction states for extra distillation; no room data."""
from vcommon import *
from corpus import package_entry
import project
if __name__=='__main__':
    project.initialize()
    dest=V/'assets/empty'
    dest.mkdir(exist_ok=True)
    all_rows=[x for x in rows(R/'final/physics.csv') if x['condition']=='center' and x['success']=='1']
    # Deterministic subset of the earlier empty-scene successes, never the four room tasks.
    for sample in all_rows[:12]:
        p=R/sample['job']
        s=read(p/'summary.json')
        assert s['sha256']==cksha and s['runner']==sha(X/'lite/policy_basket_woven_trial.py')
        assert s['complete_success'] and s['policy_calls']==160
        package_entry(p,dest/(sample['id']+'.npz'),'empty_training_extra')
