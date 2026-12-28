"""Robust release orientation ablation for short translations as alternative *inspection* hypotheses.
No claim that any contact forces or actuator motion are feasible. Official
parking remains unchanged in conventional score tables. The moving item is
selected by a separate, sealed single-instance proposal.
"""
from pathlib import Path
from collections import defaultdict,Counter
import sys,math,json,os
import numpy as np,cv2
from scipy import ndimage as ndi
from v1_release import R,ROOT,read,sha,emit,table
from v1_transport import Transfer,connector
from v1_guard import view as problem
from perception import rotation
from staging import obstacle,dilated,LIB
import planner
def layers(scene,obj,engine,j):
    occ,base=engine.context([],j)
    kernel=obstacle(obj.asset,round(obj.yaw,3)).copy()
    n=kernel.shape[-1]//2
    with np.load(LIB/(obj.asset+'.npz')) as z:
        v=z['vertices']@rotation(obj.yaw).T
        faces=v[z['faces']]
    low=faces[(faces[:,:,2].max(1)>0.)&(faces[:,:,2].min(1)<.125)]
    for tri in np.rint(low[:,:,:2]/.03).astype('i4')+n:
        assert tri.min()>=0 and tri.max()<2*n+1
        cv2.fillConvexPoly(kernel[0],tri,1)
    center=scene.cell(obj.xy)
    free=~dilated(occ,kernel)
    return v,kernel,free,base
def valid(mask,seq):
    y,x=np.array(seq).T
    return bool(mask[y,x].all() and mask[y[1:],x[:-1]].all() and mask[y[:-1],x[1:]].all())
def bridge(mask,*points):
    if not all(mask[p] for p in points):return False
    z=cv2.connectedComponents(mask.astype('uint8'),connectivity=4)[1]
    return all(z[p]==z[points[0]] for p in points[1:])
def interp(scene,a,d,distance):
    return [scene.cell(np.asarray(a)+d*t) for t in np.linspace(0,distance,max(2,1+int(math.ceil(distance/.01))))]
def choose(engine,j,assignments,angle_set):
    sc=engine.scene;o=sc.items[j]
    v,kernel,whole,base=layers(sc,o,engine,j)
    pre,cc=engine.layer([])
    margin=ndi.binary_erosion(whole,np.ones((3,3),bool))
    k=planner.kernels(str(LIB/(o.asset+'.npz')),round(o.yaw,3))['nominal']
    big=ndi.binary_dilation(k,np.ones((3,3),bool))
    # Both post-motion paths must be valid on the union of all 27
    # perturbed positions-orientations. The preceding linear sweep still
    # assumes a fixed yaw, so retain cell margin on that sweep as well.
    spread=[planner.kernels(str(LIB/(o.asset+'.npz')),round((o.yaw+angle)%360.,3))['nominal'] for angle in (-3.,0.,3.)]
    sz=max(len(z) for z in spread+[k])
    wide=np.maximum.reduce([np.pad(z,(sz-len(z))//2) for z in spread+[k]])
    wide=ndi.binary_dilation(wide,np.ones((3,3),bool))
    codes=('unblocked','object_can_slide','rear_access','base_follows','retreat','guarded','robust_yaw')
    cache={tid:dict(task=tid,key=o.key,asset=o.asset,start=list(a),goal=list(b),object_start_xy=list(o.xy),yaw_deg=o.yaw,official_park=list(o.park),straight_to_park_m=math.dist(o.xy,o.park),stages={name:None for name in codes},proposal=None,profile=None,physical_execution_authorized=False) for tid,(a,b) in assignments.items()}
    normalized={tid:(sc.cell(a),sc.cell(b)) for tid,(a,b) in assignments.items()}
    margins=ndi.distance_transform_edt(base)*.03
    tests=defaultdict(list)
    for heading in angle_set:
        d=rotation(heading)[:2,0]
        extent=-float((v[:,:2]@d).min())
        offset=max(.52,.42+extent)
        starts=[]
        for h in (offset,offset+.06,offset+.12):
            if h>1.02:continue
            here=np.asarray(o.xy)-d*h
            try:p=sc.cell(here)
            except ValueError:continue
            if not pre[p]:continue
            starts.append((h,here,p))
        for distance in (.09,.18,.27,.36,.45,.54,.63,.72,.81,.90,.99,1.08,1.17):
            end=np.asarray(o.xy)+distance*d
            try:target=sc.cell(end)
            except ValueError:break
            post=base&~planner.stamp(base.shape,k,target)
            ends={tid for tid,(a,b) in normalized.items() if post[a] and post[b]}
            if not ends:continue
            labels=cv2.connectedComponents(post.astype('uint8'),connectivity=4)[1]
            for tid in sorted(ends):
                a,b=normalized[tid]
                if labels[a]!=labels[b]:continue
                r=cache[tid]['stages']
                def retain(name):
                    if r[name] is None or distance<r[name]:r[name]=distance
                retain('unblocked')
                sweep=interp(sc,o.xy,d,distance)
                if not valid(whole,sweep):continue
                retain('object_can_slide')
                for offset_m,start,p in starts:
                    if not cc[a] or cc[a]!=cc[p]:continue
                    retain('rear_access')
                    line=interp(sc,start,d,distance)
                    if not valid(base,line):continue
                    # Check the separation from the moving instance on the
                    # exact rounded grids, not only at start and end.
                    rel=np.subtract(line,sweep)+np.array(k.shape)//2
                    inside=((rel>=0)&(rel<np.array(k.shape))).all(axis=1)
                    if k[tuple(rel[inside].T)].any():continue
                    retain('base_follows')
                    last=line[-1]
                    if labels[b]!=labels[last]:continue
                    retain('retreat')
                    roomy=base&~planner.stamp(base.shape,big,target)
                    robust=valid(margin,sweep) and bridge(roomy,a,b,last)
                    if robust:retain('guarded')
                    turn_ok=robust and bridge(base&~planner.stamp(base.shape,wide,target),a,b,last)
                    if turn_ok:retain('robust_yaw')
                    clearance=float(margins[tuple(np.array(line).T)].min())
                    rec=dict(yaw_deg=float(heading),distance_m=distance,offset_m=offset_m,reach_to_projected_surface_m=offset_m-extent,direction=d.tolist(),post_xy=end.tolist(),proxy_start_xy=start.tolist(),proxy_end_xy=(start+distance*d).tolist(),grid_margin_m=clearance,cell_margin=bool(robust),yaw_margin=bool(turn_ok),base_from=[int(z) for z in p],base_to=[int(z) for z in last])
                    tests[tid].append(rec)
                    if turn_ok:break
    for tid,rows in tests.items():
        top=min(rows,key=lambda r:(not r['yaw_margin'],not r['cell_margin'],r['distance_m'],-r['grid_margin_m'],r['offset_m'],r['yaw_deg']))
        a,b=normalized[tid];p=tuple(top['base_from']);last=tuple(top['base_to'])
        post=base&~planner.stamp(base.shape,wide if top['yaw_margin'] else big if top['cell_margin'] else k,sc.cell(top['post_xy']))
        incoming=connector(sc,pre,a,p)
        egress=connector(sc,post,last,b);restart=connector(sc,post,a,b)
        assert incoming and egress and restart
        summary=cache[tid]
        top.update(entry=incoming,exit=egress,from_origin_after=restart)
        summary.update(proposal=top,profile='paired_contact_and_dynamic_review',candidates=len(rows),different_from_marker_m=math.dist(o.park,top['post_xy']))
    return cache
def run(out,sid,mode):
    if mode=='known':data,sc,slots,digest=problem(sid,R/'known_v1b')
    else:
        t=sid+mode;z=R/('v1pick'+t);chk=read(z/'choice.json')
        assert read(z/'complete.json')['policy']==sha(z/'choice.json')
        data,sc,slots,digest=problem(sid,R/('v1plan'+t),chk['tag'])
    rows={};counts=Counter();checks=[]
    if sc is not None:
        engine=Transfer(sid,sc,{})
        for i,o in enumerate(sc.items):
            selected={p['task']:(p['start'],p['goal']) for p in slots.values() if p['selected']==[o.key] and p['route']}
            if not selected:continue
            assert all(o.key not in slots[t].get('protected_objects',[]) for t in selected)
            more=choose(engine,i,selected,np.arange(0,360,15))
            rows.update(more)
    dest=out/sid
    for tid,v in rows.items():
        emit(dest/(tid+'.json'),v)
        counts.update({k:1 for k,p in v['stages'].items() if p is not None})
        action=v.get('proposal')
        checks.append(dict(task=tid,key=v['key'],asset=v['asset'],official_m=v['straight_to_park_m'],**v['stages'],planned_m=action and action['distance_m'],heading=action and action['yaw_deg'],to_marker=v.get('different_from_marker_m'),trajectory_m=action and (action['entry']['length_m']+action['distance_m']+action['exit']['length_m'])))
    if checks:table(dest/'tasks.csv',checks)
    emit(dest/'summary.json',dict(scene=sid,mode=mode,source=digest,n=len(rows),counts=counts,cases={t:sha(dest/(t+'.json')) for t in rows},code=sha(Path(__file__)),physical_execution_authorized=False,scope='Observed or oracle single-object choices, 24 directions and 13 lengths with a 36 cm body check and a trailing base. No arm envelope, mechanical contact, rotation, friction model or exact parking. The yaw variant tests common post-motion paths for nine cells and three angles at ±3°. One-cell margin adds the neighborhood at release and object sweep, not a general safety certificate.'))
    print('SLIDE',sid,len(rows),dict(counts),flush=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve();mode=sys.argv[2]
    assert __debug__ and dest.parent==R
    for sid in sys.argv[3:]:
        assert sid in ['S%02d'%j for j in range(1,11)] and not (dest/sid).exists()
        run(dest,sid,mode)
