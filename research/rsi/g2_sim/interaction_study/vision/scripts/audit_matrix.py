from vcommon import *
from audit_vision import audit
def run(modes,refresh=False):
    out=[]
    for mode in modes:
        for tid in rooms:
            traj=[p for p in (V/'runs').glob(mode+'_'+tid.lower().replace('-','')+'_*') if (p/'audit.json').is_file()]
            if not traj: continue
            assert len(traj)==1
            path=traj[0];f=V/'eval'/(path.name+'.json')
            if not f.is_file():
                rec=audit(path,True)
                save(f,rec)
            else:
                rec=read(f)
                if refresh:
                    fresh=audit(path,True)
                    assert rec==fresh, (mode,tid,'trace changed')
            assert rec['task']==tid and rec['mode']==mode
            out.append(rec)
            print(mode,tid,rec['passed'],rec['strict'],rec['terminal'],rec['calls'],round(rec['peak_m'],4),rec['failure'],flush=True)
    return out
if __name__=='__main__':
    run(sys.argv[1].split(','),'--refresh'in sys.argv)
