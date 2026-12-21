"""Replay real packets offline, including deliberately wrong association and missing observations."""
from pathlib import Path
import os,sys,math
import numpy as np
from v1_release import R,ROOT,read,sha,emit,table
from bk_local2 import estimate,axis
def run(src,dst):
    assert __debug__ and src.parent==dst.parent==R and not dst.exists()
    p=read(src/'plan.json');tracks=[];z=p['object_yaw_deg']
    dst.mkdir()
    for step,point,profile in [('pre_scan',p['expected_xy'],'verify'),('post_scan',p['landing'],'released')]:
        files=sorted((src/step).glob('v*.npz'))
        if not files:continue
        previous=read(src/(step+'.json'))
        # Same observations, no perfect-state correction. Test both a missed
        # camera and several intentionally wrong target hypotheses.
        tests=[('real',files,point,z),('drop',files[:1],point,z),('repeat',files[:1]*2,point,z),('opposite',files,point,z+180.),('swap_axis',files,point,z+90.)]
        tests+=[('shift%d'%j,files,np.add(point,xy),z)for j,xy in enumerate([[.16,0.],[-.16,0.],[0.,.16],[0.,-.16]])]
        for tag,x,loc,h in tests:
            v=estimate(x,loc,p['asset'],h,profile)
            emit(dst/(step+'_'+tag+'.json'),v)
            ref=tag in ('real','opposite')
            tracks.append(dict(scan=step,test=tag,desired=int(ref),accepted=int(v['accepted']),correct=int(ref==v['accepted']),status=v['status']))
            if tag=='real':
                print('TRACK',step,'original',previous['accepted'],'new',v['status'],v.get('checks'),round(v.get('xy_residual_m',-1)*1000,3),round(v.get('min_heading_error_deg',-1),3),flush=True)
    rows=[]
    # Only now open the independent simulator samples to score the replay.
    trajectory=read(src/'samples.json')
    for step,event in [('pre_scan','dock'),('post_scan','stand_upright')]:
        f=dst/(step+'_real.json')
        if not f.exists():continue
        k=[r for r in trajectory if r['phase']==event][-1]
        for alg,path in [('broad',src/(step+'.json')),('oriented',f)]:
            v=read(path);a=v.get('estimate')
            rows.append(dict(scan=step,method=alg,accepted=int(v['accepted']),asset=a and a['asset'],error_mm=a and 1000.*math.dist(a['xy'],k['object'][:2]),axis_error_deg=a and axis(a['yaw']-math.degrees(k['object_yaw'])),fit_mm=a and 1000.*a['fit_m']))
            if step=='post_scan'and alg=='oriented'and v['accepted']:
                from bk_staged import replan
                alt=replan(p,src/'layers.npz',v,k['base'])
                emit(dst/'counterfactual.json',alt)
                print('WOULD_REPLAN',alt['found'],flush=True)
    table(dst/'tests.csv',tracks);table(dst/'metrics.csv',rows)
    emit(dst/'summary.json',dict(src=src.name,controller=sha(src/'controller.py'),engine=sha(ROOT/'scripts/bk_local2.py'),test=sha(Path(__file__)),tests=len(tracks),correct=sum(t['correct']for t in tracks),metrics=rows,files={p.name:sha(p)for p in dst.iterdir()},physical_execution_authorized=False))
    print('TESTED',len(tracks),[z['scan']+'.'+z['test']for z in tracks if not z['correct']],flush=True)
if __name__=='__main__':run(*(Path(x).resolve()for x in sys.argv[1:3]))
