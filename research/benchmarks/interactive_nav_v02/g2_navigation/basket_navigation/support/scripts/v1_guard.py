"""Extra *simulation* geometry guard for an already sealed placement proposal.
The guard reads static collision projections, supplied public maps, selected
objects and their measured or explicitly oracle poses. It never sees a desired
score, task class, contact trace or target route. It cannot add a relocation.
"""
from pathlib import Path
import os,sys,math,hashlib
import cv2,numpy as np
from scipy import ndimage as ndi
from v1_oracle import model,planner,read,R,sha,emit,table
from v1_plan import occupancy
from v1_views import PUBLIC
def load_geo(sid,scenes):
    d=scenes/sid;q=read(d/'summary.json')
    assert q['baseline']==sha(R/'release01/inputs'/(sid+'.npz')) and q['derived']==sha(d/'static.npz')
    with np.load(d/'static.npz') as f:return {k:f[k] for k in f.files}

def check_route(s,points,mask,start,goal):
    if points is None or len(points)<2:return False
    way=np.array([s.cell(p) for p in points])
    if tuple(way[0])!=start or tuple(way[-1])!=goal:return False
    y,x=way.T
    return bool((np.abs(np.diff(way,axis=0))<=1).all() and mask[y,x].all() and mask[y[1:],x[:-1]].all() and mask[y[:-1],x[1:]].all())
def measure(s,points,layer):
    if not points:return None
    idx=np.array([s.cell(p) for p in points])
    return float(layer[tuple(idx.T)].min())
def strip(assets):
    return {k:{f:x[f] for f in ['xy','yaw','asset']} for k,x in assets.items()}
def view(sid,source,stream=None):
    job=read(PUBLIC/'inputs'/(sid+'.json'))
    if stream:
        seal=read(source/'sealed.json')
        assert seal['scene']==sid and not seal['physical_execution_authorized']
        assert sha(PUBLIC/'inputs'/(sid+'.json'))==seal['prior']
        record='fusion/'+stream+'.json';f=source/record
        assert sha(f)==seal['predictions'][record]
        z=read(f);obs=strip(z['measurements']);other=z['clutter']
        proposals=z['tasks'];digest=sha(f)
    else:
        seal=read(source/'complete.json')
        assert not seal['physical_execution_authorized']
        obs=strip(seal['layout'][sid]['objects']);other=[]
        proposals={};digest=sha(source/'complete.json')
        for t in job['tasks']:
            f=source/'proposals'/(t['id']+'.json')
            assert sha(f)==seal['tasks'][t['id']]
            proposals[t['id']]=read(f)
    scene=None
    if len(obs)==3:
        _,scene=model(PUBLIC,sid,obs)
        occupancy(scene,other)
    return job,scene,proposals,digest
def guard(sid,source,stream=None,geodir=R/'v1geo01'):
    v=load_geo(sid,geodir)
    data,scene,slots,digest=view(sid,source,stream)
    report={}
    code=sha(Path(__file__))
    if scene is not None:
        assert np.allclose(v['origin'],scene.origin) and abs(float(v['resolution'])-.03)<1.e-7 and abs(planner.R-.03)<1.e-9
        # Independent projections do not open any space.
        blocked=scene.base['blocked']|v['full']|v['low']
        distance=ndi.distance_transform_edt(~blocked)*planner.R
        by_key={it.key:i for i,it in enumerate(scene.items)}
    for t in data['tasks']:
        tid=t['id'];p=slots[tid]
        assert p['physical_execution_authorized'] is False and t['id']==p['task'] and t['start_position_m']==p['start'] and t['goal_position_m']==p['goal']
        rec=dict(task=tid,source=digest,selected=p['selected'],status='held_upstream',start=p['start'],goal=p['goal'],route=None,original_m=p['distance_m'],original_min_static_m=None,new_min_static_m=None,distance_m=None,goal_radius_m=t['goal_tolerance_m'],reachable_disk_cells=None,closest_reachable_m=None,first_flag=None,flags=[],approach_risks=[],physical_execution_authorized=False)
        if p['route'] is not None:
            assert scene is not None
            ids=tuple(sorted(by_key[z] for z in p['selected']))
            assert not set(p['selected'])&set(p.get('protected_objects',[]))
            s=scene.cell(p['start']);g=scene.cell(p['goal'])
            expected=scene.state(ids,'nominal')[0]
            assert check_route(scene,p['route'],expected,s,g)
            ok=expected&(distance>.36)
            assert not (ok&~expected).any()
            rec['original_min_static_m']=measure(scene,p['route'],distance)
            rec['flags']=[k for k,a in [('start',s),('center',g)] if not ok[a]]
            hazards=[]
            for step in p['actions']:
                k=step['key'];j=by_key[k]
                xy=step['review']['approach_xyyaw']
                if xy is None or distance[scene.cell(xy)]<=.36:hazards.append('approach_'+k)
                if (scene.masks[j][1]['fit']&blocked).any():hazards.append('parking_'+k)
            rec['approach_risks']=hazards
            if check_route(scene,p['route'],ok,s,g):
                rec.update(status='kept',route=p['route'],distance_m=p['distance_m'])
            else:
                way=np.array([scene.cell(q) for q in p['route']])
                risk=np.flatnonzero(~ok[tuple(way.T)])
                if len(risk):rec.update(first_flag=dict(index=int(risk[0]),xy_m=p['route'][int(risk[0])]))
                length,alt=planner.shortest_route(ok,s,g)
                if alt is not None:
                    xy=scene.world(alt).round(6).tolist()
                    assert check_route(scene,xy,ok,s,g)
                    rec.update(status='rerouted',route=xy,distance_m=length)
                else:
                    labels=ndi.label(ok,planner.FOUR)[0]
                    reach=(labels==labels[s])&ok if labels[s] else np.zeros_like(ok)
                    y,x=np.ogrid[:ok.shape[0],:ok.shape[1]]
                    d=planner.R*np.hypot(y-g[0],x-g[1])
                    disk=int((reach&(d<=t['goal_tolerance_m'])).sum())
                    rec.update(status='hold_center' if disk else 'hold_no_disk',reachable_disk_cells=disk,closest_reachable_m=float(d[reach].min()) if reach.any() else None)
                    if not rec['flags']:rec['flags'].append('connectivity')
            rec['new_min_static_m']=measure(scene,rec['route'],distance)
        report[tid]=rec
    return dict(scene=sid,stream=stream,source=digest,code=code,static=sha(geodir/sid/'static.npz'),tasks=report,physical_execution_authorized=False,scope='Keep the same relocation subset. Additional map from USD collision owners, including low meshes, and >0.36 m center gap. Paths after relocation only, not driver trajectories. Inspect approach and parking flags separately. The disk test is a diagnostic, not a tolerance override.')
def run(out,source,sids):
    assert __debug__ and out.parent==source.parent==R and not out.exists()
    out.mkdir()
    jobs={}
    for sid in sids:
        name=sid if source.name=='known_v1b' else sid+'_36'
        f=out/(name+'.json')
        v=guard(sid,source,None if name==sid else name)
        emit(f,v)
        jobs[name]=sha(f)
        print('GUARD',name,sum(z['status']=='kept' for z in v['tasks'].values()),sum(z['status']=='rerouted' for z in v['tasks'].values()),sum(bool(z['route']) for z in v['tasks'].values()),flush=True)
    emit(out/'complete.json',dict(source=source.name,checksums=jobs,physical_execution_authorized=False))
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3:])
