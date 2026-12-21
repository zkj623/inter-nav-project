"""Cross-check the published V1 occupancy, not just archive integrity.
Never change upstream files. Inputs and derived results live in distinct trees.
"""
from v1_release import *
import sys,math
def reconstructed(sid):
    import independent_audit as ia
    import upgrade_connectivity as uc
    assert abs(float(np.load(V/sid/'evaluation_grid.npz')['resolution'])-.03)<1.e-6
    ia.R=.03;uc.R=.03
    e=ia.Evaluator.__new__(ia.Evaluator)
    e.sid=sid;e.meta=read(V/sid/'episodes.json')
    with np.load(V/sid/'evaluation_grid.npz') as z:e.grid={k:z[k] for k in z.files}
    e.obj=e.meta['objects'];e.by_key={o['instance_id']:i for i,o in enumerate(e.obj)}
    e.opts=[c for n in range(len(e.obj)+1) for c in itertools.combinations(range(len(e.obj)),n)]
    e.proj={(o['asset_id'],o['yaw_deg']):uc.asset_kernels(MODEL/'object_assets'/(o['asset_id']+'.npz'),o['yaw_deg']) for o in e.obj}
    e.maps={(m,s):uc.nav_with(e.grid[m],e.obj,e.proj,m,s) for m in ['nominal','optimistic'] for s in e.opts}
    return e
def masks(e):
    out={}
    for m in ('nominal','optimistic'):
        out['initial_'+m]=int(np.count_nonzero(e.maps[m,()]!=e.grid['initial_'+m]))
    a=e.maps['nominal',e.opts[-1]]
    b=e.grid['cleared_nominal']
    out['stored_free_only']=int((b&~a).sum())
    out['rebuilt_free_only']=int((a&~b).sum())
    return out
def compare(dest):
    assert __debug__ and dest.parent==R and not dest.exists()
    dest.mkdir()
    items=[];scenes=[];rows=[]
    for i in [7,2,1,3,4,5,6,8,9,10]:
        sid='S%02d'%i
        e=reconstructed(sid)
        import upgrade_connectivity as uc
        metric=masks(e)
        a=e.maps['nominal',e.opts[-1]]
        b=e.grid['cleared_nominal']
        scenes.append(dict(scene=sid,**metric,stored_cells=int(b.sum()),rebuilt_cells=int(a.sum()),exact_states='|'.join(''.join(str(z) for z in c) or 'initial' for c in e.opts if np.array_equal(e.maps['nominal',c],b)),episodes=sha(V/sid/'episodes.json'),grid=sha(V/sid/'evaluation_grid.npz')))
        for j,o in enumerate(e.obj):
            pos=[]
            for k in ('','parking_'):
                err=np.linalg.norm(np.asarray(o[k+'cell'])-e.xycell(o[k+'position_m']))
                pos.append(float(err))
            assert max(pos)==0.
            m=uc.stamp(a.shape,e.proj[o['asset_id'],o['yaw_deg']]['nominal'],o['parking_cell'])
            y,x=np.ogrid[:a.shape[0],:a.shape[1]]
            other=np.hypot(y-o['parking_cell'][0],x-o['parking_cell'][1])
            items.append(dict(scene=sid,key=o['instance_id'],pos_cell_error=pos[0],park_cell_error=pos[1],nominal_projection=int((m&e.grid['nominal']).sum()),conflict=int((m&b&~a).sum()),closest_extra_blocked_cell_m=float(other[a&~b].min()*.03) if (a&~b).any() else None))
        count=0
        for t in e.meta['tasks']:
            c=t['reference_state']=='all_objects_parked'
            assert c==(t['class']=='interaction_required') and (c or t['reference_state']=='initial_layout')
            s=tuple(t['start_cell']);g=tuple(t['goal_cell'])
            path=t['reference_route_xy_m']
            choose=e.opts[-1] if c else ()
            orig=e.check_path(path,b if c else e.grid['initial_nominal'],s,g)
            actual=e.check_path(path,e.maps['nominal',choose],s,g)
            cost=float(np.linalg.norm(np.diff(np.asarray(path)[:,:2],axis=0),axis=1).sum())
            minimum={}
            for kind,conn in [('nominal',4),('optimistic',8)]:
                minimum[kind]=next((len(subset) for subset in e.opts if e.flood(e.maps[kind,subset],s,g,conn)),-1)
            ids=tuple(sorted(t.get('optimistic_relocation_subset',[])))
            legal=e.flood(e.maps['optimistic',ids],s,g,8)
            good=legal and minimum['optimistic']==len(ids)
            count+=int(actual and orig and good)
            rows.append(dict(task=t['id'],scene=sid,state=t['reference_state'],length_error_m=abs(cost-t['cleared_route_length_m']),stored_grid_path=int(orig),rebuilt_grid_path=int(actual),possible_nominal=int(e.flood(e.maps['nominal',choose],s,g,4)),minimum_nominal=minimum['nominal'],minimum_optimistic=minimum['optimistic'],optimistic_valid=int(good)))
        print('GRID',sid,*metric.values(),count,flush=True)
    table(dest/'objects.csv',items)
    table(dest/'grids.csv',scenes)
    table(dest/'reference.csv',rows)
    totals={k:sum(v[k] for v in scenes) for k in metric}
    counts={k:sum(v[k] for v in rows) for k in ['stored_grid_path','rebuilt_grid_path','possible_nominal','optimistic_valid']}
    emit(dest/'summary.json',dict(totals=totals,changed=[v['scene'] for v in scenes if any(v[k] for k in metric)],n=len(rows),checks=counts,max_length_delta_m=max(z['length_error_m'] for z in rows),positions_checked=len(items)*2,definition='Stored free only means the released cleared_nominal cell is free, but rasterizing the three explicit parking cells with the upstream kernel blocks it. Rebuilt free only is the reverse. Each task is tested on its declared reference_state. No physics claim.',physical_execution_authorized=False))
    print('CHECKED',*totals.values(),*counts.values(),flush=True)
if __name__=='__main__':compare(Path(sys.argv[1]).resolve())
