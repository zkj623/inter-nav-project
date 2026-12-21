"""Replay sealed multi-stage plans without importing the search policy.
Rebuild footprints, stage transition invariants and routes independently.
No evaluation maps, privileged inputs or task labels flow back into the planner.
"""
import sys,os,math,cv2,csv,json
import numpy as np
from pathlib import Path
from scipy import ndimage as nd
from collections import Counter
from v1_release import R,ROOT,MODEL,read,sha,emit,table
from v1_checked import evaluator
cv2.setNumThreads(1)
P=.03
def cells(v,start,end):
    a=np.asarray(v)
    assert a.ndim==2 and a.shape[1]==2 and len(a)>=1 and np.issubdtype(a.dtype,np.integer)
    assert start is None or np.array_equal(a[0],start)
    assert end is None or np.array_equal(a[-1],end)
    steps=np.abs(np.diff(a,axis=0))
    assert np.all(np.max(steps,axis=1)==1)
    return np.vstack([a,np.column_stack((a[1:,0],a[:-1,1])),np.column_stack((a[:-1,0],a[1:,1]))]),P*np.linalg.norm(steps,axis=1).sum()
def line(v):
    n=4*max(map(abs,v));base=np.rint((np.arange(n+1)[:,None]/n)*v).astype('i4')
    return np.unique(np.vstack((base,np.c_[base[1:,0],base[:-1,1]],np.c_[base[:-1,0],base[1:,1]])),axis=0)
def clear(bad,coords):
    return bool(np.all((coords>=0)&(coords<bad.shape)) and not np.any(bad[tuple(coords.T)]))
def footprint_clear(bad,coords,offsets):
    for i in range(0,len(coords),192):
        if not clear(bad,(coords[i:i+192,None,:]+offsets).reshape(-1,2)):return False
    return True
def block(mask,center,offsets):
    q=np.array(center)+offsets
    q=q[((q>=0)&(q<mask.shape)).all(1)]
    mask[tuple(q.T)]=True
def shape(asset,nominal_yaw,reference=None,wide=False):
    path=MODEL/'object_assets'/(asset+'.npz')
    with np.load(path)as z:
        v=z['vertices'].astype(float);tri=z['faces'].astype(int)
    radius=int(np.ceil(np.max(np.linalg.norm(v[:,:2],axis=1))/P))+24
    mask=np.zeros((1+2*radius,1+2*radius),'u1')
    for deg in ([nominal_yaw-3.,nominal_yaw,nominal_yaw+3.]if wide else[nominal_yaw]):
        a=math.radians(deg)
        p=(v[:,0]+1j*v[:,1])*np.exp(1j*a)/P
        xy=np.rint(np.stack([p.real,p.imag],axis=1)).astype('i4')+radius
        for f in xy[tri]:cv2.fillConvexPoly(mask,f,1)
    dist=nd.distance_transform_edt(mask==0)*P
    walk=dist<=.36
    if reference is not None:block(walk,(radius,radius),np.argwhere(reference)-np.array(reference.shape)//2)
    contact=dist<=.05
    if wide:
        walk=nd.maximum_filter(walk,size=3)
        contact=nd.maximum_filter(contact,size=3)
    return np.argwhere(walk)-radius,np.argwhere(contact)-radius
class Review:
    def __init__(self,sid):
        self.sid=sid
        self.env=evaluator(sid)
        root=R/'cpuv101/cpu/inputs/rooms'/sid
        self.root=root
        a=read(root/'request.json');b=read(root/'estimates.json')
        self.keys=[q['key']for q in a['inventory']]
        self.obs=b['measurements']
        with np.load(root/'static.npz')as f:
            self.shape=f['nominal'].shape;self.origin=f['origin']
            hard=f['blocked'].copy();keep=f['nominal'].copy()
            assert np.array_equal(keep,self.env.grid['nominal'])
            if b['clutter']:
                unknown=np.zeros(self.shape,'u1')
                for x in b['clutter']:
                    xy=np.rint((np.asarray(x['hull_xy'])-self.origin)/P).astype('i4')
                    cv2.fillConvexPoly(unknown,xy,1)
                distance=nd.distance_transform_edt(unknown==0)*P
                keep&=distance>.51;hard|=distance<=.15
            self.hard=hard|f['collision']
        margin=nd.distance_transform_edt(~self.hard)*P
        self.blind=margin<=.06
        self.invalid=~keep|(margin<=.36)
        self.true={q['instance_id']:q for q in self.env.obj}
        self.proj={}
        for key in self.keys:
            u=self.obs[key];v=self.true[key]
            assert u['asset']==v['asset_id']
            ref=self.env.proj[v['asset_id'],v['yaw_deg']]['nominal']
            self.proj[key,'perceived']=shape(u['asset'],u['yaw'])
            self.proj[key,'actual']=shape(u['asset'],v['yaw_deg'],ref)
            self.proj[key,'band']=shape(u['asset'],v['yaw_deg'],ref,True)
    def cell(self,p):return np.rint((np.asarray(p)[:2]-self.origin)/P).astype(int)[::-1]
    def validate(self,plan,task,mode):
        root=self.root
        assert plan['task']==task['id'] and not plan['physical_execution_authorized']
        assert plan['estimates']==sha(root/'estimates.json') and plan['static']==sha(root/'static.npz')
        assert plan['requested']==sha(root/'request.json') and np.allclose(self.origin,plan['origin'],rtol=0.,atol=1e-7)
        assert plan['selection_source']==sha(R/'cpuv101/run/tasks'/(task['id']+'.json'))
        goal=task['goal_cell'];initial=task['start_cell']
        assert plan['start']==initial and plan['goal']==goal
        branch=plan['plan'];assert branch and not branch['authorized']
        assert sorted(q['key']for q in branch['stages'])==sorted(plan['original_selection'])
        errors=[];counts=Counter()
        predicted={k:self.cell(self.obs[k]['xy']) for k in self.keys}
        real={k:np.asarray(self.true[k]['cell']) for k in self.keys}
        loc=(predicted if mode=='perceived'else real).copy()
        landed=set();cursor=initial
        def masks(skip=None):
            bad=self.invalid.copy();blind=self.blind.copy();obs=self.hard.copy()
            for k,pt in loc.items():
                if k==skip:continue
                m='band' if mode=='band'and k in landed else 'actual'if mode=='band'else mode
                disk,hull=self.proj[k,m]
                block(bad,pt,disk);block(blind,pt,hull);block(obs,pt,hull)
            return bad,blind,obs
        def check(value,tag):
            counts[tag]+=1
            if not value:errors.append(tag)
        def verify_route(record,begin,last,forbidden,tag):
            points,length=cells(record['cells'],begin,last)
            assert abs(record['distance_m']-length)<1e-5
            check(clear(forbidden,points),tag)
            return length
        coupled=0.;distance=0.
        for r in branch['stages']:
            k=r['key'];d=np.asarray(r['offset_rc']);asset=self.true[k]['asset_id']
            assert not r['authorized'] and k not in landed and asset==r['asset']
            assert self.obs[k]['supported'] and self.obs[k]['seen']>=2 and self.obs[k]['fit_mm']<6.
            assert np.array_equal(r['initial_cell'],predicted[k])
            assert .52<=np.linalg.norm(d)*P<=1.02
            assert np.allclose([math.sin(r['base_yaw_rad']),math.cos(r['base_yaw_rad'])],-d/np.linalg.norm(d))
            entry=r['entry'];guide=r['object'];path=np.asarray(guide['cells'])
            base=np.asarray(r['base_coupled_cells'])
            assert np.array_equal(base,path+d)
            pre=masks()[0];free,blind,obs=masks(k)
            distance+=verify_route(entry,cursor,base[0],pre,'entry')
            sweep,length=cells(path,predicted[k],r['landing_cell'])
            assert abs(length-guide['distance_m'])<1e-5
            motion=sweep+loc[k]-predicted[k]
            delta=d+predicted[k]-loc[k]
            m='actual' if mode=='band'else mode
            robot,hull=self.proj[k,m]
            check(clear(free,sweep+d),'base_guided')
            check(footprint_clear(obs,motion,hull),'object_guided')
            check(footprint_clear(blind,motion,line(delta)),'line_of_sight')
            check(not np.any((robot==delta).all(1)),'object_separation')
            cursor=base[-1];loc[k]=path[-1]+loc[k]-predicted[k];landed.add(k)
            if mode=='band':hull=self.proj[k,'band'][1]
            check(clear(obs,loc[k]+hull),'placement')
            check(not masks()[0][tuple(cursor)],'can_release')
            coupled+=length
        last=masks()[0]
        length=verify_route(branch['exit'],cursor,goal,last,'depart')
        check_final=verify_route(branch['after_from_start'],initial,goal,last,'reopened')
        assert abs(coupled-branch['coupled_m'])<1e-6 and abs(distance+coupled+length-branch['whole_base_m'])<1e-6
        return dict(ok=int(not errors),flags='|'.join(sorted(set(errors))),steps=sum(counts.values()))
def check(folder,dst):
    assert __debug__ and folder.parent==dst.parent==R and not dst.exists()
    h=read(folder/'summary.json')
    assert len(h['hashes'])==100 and h['table']==sha(folder/'tasks.csv') and h['baseline']==sha(R/'cpuv101/run/summary.json')
    assert h['code'] in {sha(p)for p in (ROOT/'scripts').glob('v1_relay*.py')}
    rows=[]
    for sid in h['rooms']:
        e=Review(sid)
        for task in e.env.meta['tasks']:
            tid=task['id'];p=folder/'tasks'/(tid+'.json');assert sha(p)==h['hashes'][tid]
            plan=read(p)
            b=plan['plan']
            r=dict(task=tid,n=plan['stage_count'],kind=plan['kind'],issued=int(bool(b)),off_marker=b and b['off_marker'],guided_m=b and b['coupled_m'],travel_m=b and b['whole_base_m'])
            for mode in ['perceived','actual','band']:
                z=e.validate(plan,task,mode)if b else dict(ok=0,flags='',steps=0)
                r.update({mode+'_'+k:v for k,v in z.items()})
            rows.append(r)
        print('CHECKED',sid,len(rows),flush=True)
    summary=[]
    for klass in ['all','navigation','interaction','single','multiple']:
        for key in ['any','marked','off_marker']:
            selected=[r for r in rows if {'all':True,'navigation':r['n']==0,'single':r['n']==1,'interaction':r['n']>0,'multiple':r['n']>1}[klass]]
            q=[r for r in selected if r['issued'] and (key=='any' or (r['off_marker']==0)==(key=='marked'))]
            summary.append(dict(subset=klass,mode=key,n=len(selected),issued=len(q),perceived=sum(r['perceived_ok']for r in q),actual=sum(r['actual_ok']for r in q),band=sum(r['band_ok']for r in q),stages=sum(r['n']for r in q if r['actual_ok']),guided_m=sum(r['guided_m']for r in q if r['actual_ok'])))
    dst.mkdir();table(dst/'tasks.csv',rows);table(dst/'groups.csv',summary)
    emit(dst/'summary.json',dict(input=folder.name,source=sha(folder/'summary.json'),code=sha(Path(__file__)),stats=summary,tables={k:sha(dst/k)for k in ['tasks.csv','groups.csv']},physical_execution_authorized=False,scope='Independent disk, line, and all-height object margin checks along complete projected chains. Actual uses original model geometry yaw and initial cells at evaluation only. Band uses the union of all 9 cell offsets and -3, 0, 3 degree yaw errors for every landed object, including later motion and exit. No perturbation before release. Estimated capture offset persists through translation. No analysis of force, turning, joint or transient release dynamics.'))
    print('VALIDATED',[(a['subset'],a['issued'],a['perceived'],a['actual'],a['band'])for a in summary[::3]])
if __name__=='__main__':check(*(Path(k).resolve()for k in sys.argv[1:3]))
