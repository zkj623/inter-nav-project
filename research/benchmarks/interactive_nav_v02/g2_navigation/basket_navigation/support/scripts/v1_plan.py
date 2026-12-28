"""Plan from sealed RGB-D estimates, guarding unconfirmed objects and unknown space.

Upstream labels, placements and parked-state grids are used only by the
separate grade script. Code never authorizes physical motion.
"""
from pathlib import Path
import sys,os,math,csv,copy,json,types
import numpy as np,cv2
from scipy import ndimage as ndi
from local_cut import ROOT,R,LIB,read,sha,save
from contact_regions import propose
from v1_views import PLAN,PUBLIC
from v1_oracle import select_pitch,solve,model
import planner
def roster(data,measurements,fg,mode):
    assert mode in ('dino_clip','fusion','protected')
    selected={};report={};holds=[];used=set();background=[]
    for q in data['inventory']:
        key=q['key'];name=q['asset']
        hits=[i for i,b in enumerate(measurements) if b['multi']['asset']==name and (b['accepted'] or b['rescan_reasons']==['no_rgb_corroboration'])]
        if len(hits)!=1:
            holds.append(('missing_' if not hits else 'duplicate_')+key);continue
        j=hits[0];used.add(j);a=copy.deepcopy(measurements[j])
        assert not a['auto_grasp_allowed']
        m=a['multi']
        support=a['rgb']['corroboration']
        if mode=='dino_clip':
            support=[z for z in support if z in ('dino','clip')]
            a['accepted']=bool(support)
            if not a['accepted']:a['rescan_reasons']=['no_rgb_corroboration']
        assert bool(a['accepted'])==bool(support)
        angle=[m['yaw']]+list(m['other_yaws_deg'])
        selected[key]=dict(asset=name,xy=m['xy'],yaw=angle[0])
        report[key]=dict(key=key,asset=name,cluster=j,xy=m['xy'],yaw=angle[0],alternatives=angle[1:],group=m['group'],supported=bool(support),sources=support,fit_mm=m['fit_m']*1000.,seen=len(a['views']),views=sorted(a['views']),sixd=a['pose6d']['primary'],transfer=propose(a),recovered='recovery' in m,geometry_alone=not bool(support))
    for i,b in enumerate(fg):
        if i in used:continue
        assert b['cluster']==i
        h=b['boundary_xy']
        if len(h)<3 or not np.isfinite(h).all():holds.append('unbounded_clutter');continue
        background.append(dict(cluster=i,hull_xy=h,inflation_m=.51))
    return selected,report,holds,background
def inflate(scene,report,mode):
    if mode!='protected':return
    # Conservative path calculation for orientation-ambiguous observations.
    # Include all measured alternatives, +/-3 degrees and 1 cell axial offsets.
    for j,o in enumerate(scene.items):
        headings=[o.yaw,*report[o.key]['alternatives']]
        for k,xy in enumerate([o.xy,o.park]):
            center=scene.cell(xy)
            for deg in headings:
                for d in (0.,-3.,3.):
                    k2=planner.kernels(str(LIB/(o.asset+'.npz')),round((deg+d)%360.,3))
                    for name in ['nominal','fit']:
                        v=scene.masks[j][k][name]
                        v |= planner.stamp(v.shape,k2[name],center)
            for name in ['nominal','fit']:
                scene.masks[j][k][name]=ndi.binary_dilation(scene.masks[j][k][name],structure=planner.FOUR)
def occupancy(scene,background):
    locked=set();mask=np.zeros_like(scene.base['nominal'],dtype='uint8')
    if not background:return locked
    for x in background:
        uv=np.rint((np.asarray(x['hull_xy'])-scene.origin)/planner.R).astype('i4')
        cv2.fillConvexPoly(mask,uv,1)
    dist=ndi.distance_transform_edt(mask==0)*planner.R
    scene.base['nominal']&=dist>.51
    scene.base['blocked']|=dist<=.15
    for j,m in enumerate(scene.masks):
        if (m[1]['fit']&scene.base['blocked']).any() or dist[scene.cell(scene.items[j].park)]<=.51:locked.add(j)
    return locked
def packet(sid,obs,mode,public=PUBLIC):
    data=read(public/'inputs'/(sid+'.json'))
    assert data['scene']==sid and data['version']=='GRScenes-v1' and not obs['physical_execution_authorized']
    measurements=obs['measurements'];fg=obs['foreground']
    assert len(measurements)==len(fg)
    selected,items,stop,extras=roster(data,measurements,fg,mode)
    blocked=[];no_touch=[];scene=None
    if not stop:
        job,scene=model(public,sid,selected)
        assert data==job and abs(planner.R-.03)<1e-7
        inflate(scene,items,mode)
        other=occupancy(scene,extras)
        for j,o in enumerate(scene.items):
            if not items[o.key]['supported'] or j in other:
                no_touch.append(j);blocked.append(o.key)
    packets={}
    for t in data['tasks']:
        p=None
        if scene is not None:
            p=solve(scene,t,no_touch)
            assert not set(p['selected'])&set(blocked)
        if p is None:
            p=dict(task=t['id'],start=t['start_position_m'],goal=t['goal_position_m'],selected=[],actions=[],route=None,distance_m=None,physical_execution_authorized=False)
        p['reasons']=stop[:] if stop else ([] if p['route'] else ['no_supported_route'])
        p['protected_objects']=blocked
        p['unmatched_clusters']=len(extras)
        p['status']='reobserve' if not p['route'] else ('inspect_approach' if p['approach_flags'] else 'review_interaction') if p['actions'] else 'review_navigation'
        for a in p['actions']:
            v=items[a['key']]
            assert v['supported'] and not v['transfer']['authorized']
            a.update(evidence=v['sources'],region_review=v['transfer']['next_step'],ordered_mm=v['transfer']['contact_span_uncertainty']['ordered_mm'],unordered_mm=v['transfer']['contact_span_uncertainty']['unordered_mm'],authorized=False)
        packets[t['id']]=p
    return dict(scene=sid,measurements=items,clutter=extras,held=blocked,issues=stop,tasks=packets,mode=mode,physical_execution_authorized=False,scope='Survey estimates. Predictions include hypothetical movement to designated parking. Pose or contact review never authorizes a command. Missing geometry blocks route proposals. Unconfirmed evidence can only block space.')
def run(src,dest):
    assert __debug__ and src.parent==dest.parent==R and not dest.exists()
    lock=read(src/'complete.json');sid=lock['scene']
    assert lock['sealed']==sha(PLAN/'sealed.json') and not lock['physical_execution_authorized']
    assert len(lock['streams'])==4
    hashes={}
    for stream,h in lock['streams'].items():
        f=src/'observed'/(stream+'.json')
        assert h==sha(f)
        obs=read(f);assert obs['inputs']==sha(src/'frames'/stream/'complete.json')
        frames=read(src/'frames'/stream/'complete.json')
        assert frames['grid']==sha(PUBLIC/'inputs'/(sid+'.npz'))
        for k,v in frames['inputs'].items():assert v==sha(src/'frames'/stream/k)
        for mode in ('dino_clip','fusion','protected'):
            out=dest/mode/(stream+'.json')
            obj=packet(sid,obs,mode)
            obj.update(frames=frames['n'],stream=stream,source=h)
            save(out,obj)
            hashes[str(out.relative_to(dest))]=sha(out)
            print('PLAN',stream,mode,len(obj['measurements']),len(obj['held']),sum(int(k['route'] is not None) for k in obj['tasks'].values()),flush=True)
    save(dest/'sealed.json',dict(scene=sid,source=sha(src/'complete.json'),labels_used=False,code=sha(Path(__file__)),planner=sha(Path(planner.__file__)),solver=sha(ROOT/'scripts/v1_oracle.py'),prior=sha(PUBLIC/'inputs'/(sid+'.json')),predictions=hashes,physical_execution_authorized=False))
if __name__=='__main__':run(*(Path(z).resolve() for z in sys.argv[1:3]))
