"""Materialize adjusted layouts and independently audit the frozen grid contract."""
import argparse, collections, itertools, json, shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse.csgraph import dijkstra
from pxr import Usd, Sdf
import upgrade_connectivity as uc
from scale_multiobject import sha, write

def main():
    ap=argparse.ArgumentParser()
    for name in ('source','layouts','out','objects'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--only');ap.add_argument('--replace-unfrozen',action='store_true')
    a=ap.parse_args();uc.R=.03
    assert a.out.resolve() not in (a.source.resolve(),a.layouts.resolve())
    a.out.mkdir(exist_ok=True)
    snap=a.out/'scaled_source_snapshot.json'
    if not snap.exists():write(snap,{'root':str(a.source),'files':{str(p.relative_to(a.source)):sha(p) for p in a.source.rglob('*') if p.is_file()}})
    for name in ('source_snapshot.json','object_catalog.json'):shutil.copy2(a.source/name,a.out/name)
    if not (a.out/'physics_assets').exists():shutil.copytree(a.source/'physics_assets',a.out/'physics_assets')
    reports=[]
    for ep in sorted(a.layouts.glob('S*/episodes.json')):
        d=json.loads(ep.read_text());sid=d['id'];dest=a.out/sid;dest.mkdir(exist_ok=True)
        if a.only and sid!=a.only:continue
        g=dict(np.load(ep.parent/'evaluation_grid.npz'));origin=g['origin'];r=float(g['resolution']);assert r==.03
        old=json.loads((a.source/sid/'episodes.json').read_text());items=d['objects'];shape=g['floor'].shape
        assert len(items)==3 and len(d['tasks'])==10
        for o,prior in zip(items,old['objects']):
            for key in ('instance_id','asset_id','mass_kg','static_friction','dynamic_friction','dimensions_m'):assert o[key]==prior[key],(sid,key)
            for key in ('position_m','parking_position_m'):assert o[key][2]==prior[key][2]
            for field,cellfield in [('position_m','cell'),('parking_position_m','parking_cell')]:
                assert np.allclose(o[field][:2],origin+np.asarray(o[cellfield])[::-1]*r),(sid,o['instance_id'],'object/grid coordinate mismatch')
        kernels={(o['asset_id'],o['yaw_deg']):uc.asset_kernels(a.objects/(o['asset_id']+'.npz'),o['yaw_deg']) for o in items}
        nominal=uc.largest(ndi.distance_transform_edt(~g['blocked'])*r>=.36)
        optimistic=ndi.distance_transform_edt(~g['base_blocked'])*r>=.25
        initial=uc.nav_with(nominal,items,kernels,'nominal')
        initialopt=uc.nav_with(optimistic,items,kernels,'optimistic')
        cleared=uc.largest(uc.nav_with(nominal,items,kernels,'nominal',range(3)))
        # Stored maps are rebuilt rather than trusting the layout search output.
        g.update(nominal=nominal,optimistic=optimistic,initial_nominal=initial,initial_optimistic=initialopt,cleared_nominal=cleared)
        occupancy=g['blocked'].copy()
        for o in items:occupancy|=uc.stamp(shape,kernels[o['asset_id'],o['yaw_deg']]['full'],o['cell'])
        clearance=ndi.distance_transform_edt(~occupancy)*r;labels,_=ndi.label(initialopt,uc.STRUCT)
        fits=[];subsets=[]
        for count in range(4):
            for subset in itertools.combinations(range(3),count):
                occupied=np.zeros(shape,bool);valid=True
                for i,o in enumerate(items):
                    cell=o['parking_cell' if i in subset else 'cell'];mask=uc.stamp(shape,kernels[o['asset_id'],o['yaw_deg']]['fit'],cell)
                    staticok=not bool((mask&g['blocked']).any());pairoK=not bool((mask&occupied).any());valid &= staticok and pairoK
                    fits.append({'parked_subset':list(subset),'object':o['instance_id'],'static_fit':staticok,'pairwise_fit':pairoK});occupied|=mask
                ll,_=ndi.label(uc.nav_with(optimistic,items,kernels,'optimistic',subset),uc.STRUCT)
                subsets.append((subset,ll,valid))
        graphs={key:uc.graph(mask) for key,mask in [('cleared',cleared),('initial',initial),('absent',nominal)]}
        checks=[];pairs=collections.Counter()
        for task in d['tasks']:
            start,goal=tuple(task['start_cell']),tuple(task['goal_cell']);required=task['class']=='interaction_required'
            for field,cell in [('start_position_m',start),('goal_position_m',goal)]:assert np.allclose(task[field][:2],origin+np.asarray(cell)[::-1]*r)
            lab=int(labels[start]);connected=bool(lab and lab==labels[goal]);reachable=np.argwhere(labels==lab) if lab else np.empty((0,2))
            gap=float(np.linalg.norm(origin+reachable[:,::-1]*r-np.asarray(task['goal_position_m'][:2]),axis=1).min()) if len(reachable) else 0.
            routes={}
            for key,(graph,cells,index) in graphs.items():
                s,t=int(index[start]),int(index[goal]);length=None
                if min(s,t)>=0:
                    dist=dijkstra(graph,indices=s);length=float(dist[t]) if np.isfinite(dist[t]) else None
                routes[key]=length
            length=routes['cleared' if required else 'initial'];reference=np.asarray(task['reference_route_xy_m'])
            measured=float(np.linalg.norm(np.diff(reference,axis=0),axis=1).sum())
            assert length is not None and abs(measured-length)<1e-6,(task['id'],'reference not shortest',measured,length)
            rc=np.rint((reference-origin)[:,::-1]/r).astype(int)
            assert np.allclose(reference,origin+rc[:,::-1]*r)
            assert tuple(rc[0])==start and tuple(rc[-1])==goal
            route_mask=cleared if required else initial
            assert route_mask[tuple(rc.T)].all()
            delta=np.diff(rc,axis=0);assert (np.abs(delta)<=1).all() and (np.abs(delta).sum(1)>0).all()
            diagonal=np.all(delta!=0,axis=1);corners=rc[:-1][diagonal];steps=delta[diagonal]
            assert route_mask[corners[:,0]+steps[:,0],corners[:,1]].all() and route_mask[corners[:,0],corners[:,1]+steps[:,1]].all()
            witnesses=[list(ss) for ss,ll,valid in subsets if valid and ll[start] and ll[start]==ll[goal]]
            classok=(not connected and gap>.5 and bool(witnesses)) if required else (routes['absent'] is not None and abs(length-routes['absent'])<1e-7)
            task['initial_start_component']=lab;task['initial_goal_component']=int(labels[goal])
            if required:pairs[tuple(sorted((lab,int(labels[goal]))))]+=1
            check={'task':task['id'],'class':task['class'],'class_preserved':classok,'initial_connected':connected,'nearest_initial_reachable_goal_distance_m':gap,'cleared_route_exists':routes['cleared'] is not None,'reference_length_m':length,'initial_route_length_m':routes['initial'],'objects_absent_route_length_m':routes['absent'],'start_clearance_m':float(clearance[start]),'goal_clearance_m':float(clearance[goal]),'rotation_radius_0_44_clear':bool(clearance[start]>.44),'minimum_5m_passed':length>=5.}
            check['passed']=bool(classok and check['cleared_route_exists'] and clearance[start]>.44 and clearance[goal]>.44 and length>=5)
            task.update(cleared_route_length_m=length,scaled_geometry_passed=check['passed'],initial_optimistic_connected=connected,reference_state='all_objects_parked' if required else 'initial_layout',validation='adjusted geometry audited; robot execution pending')
            if required:
                assert len(task['optimistic_relocation_subset'])==len(witnesses[0])
                assert task['optimistic_relocation_subset'] in witnesses
                assert task['minimum_relocations_in_optimistic_model']==len(witnesses[0])>0
            checks.append(check)
        assert collections.Counter(t['class'] for t in d['tasks'])=={'interaction_required':8,'no_interaction_optimal':2}
        assert len(pairs)>=3,(sid,'insufficient initial region pairs',pairs)
        assert d['task_diversity']['route_corridor_iou_max_after']<=.65
        assert d['task_diversity']['maximum_endpoint_reuse']<=2
        witness_objects={i for t in d['tasks'] if t['class']=='interaction_required' for i in t['optimistic_relocation_subset']}
        assert len(witness_objects)>=2,(sid,'insufficient interaction object coverage')
        assert d['task_diversity']['required_length_band_counts']=={'short':3,'medium':3,'long':2}
        core=nominal&(ndi.distance_transform_edt(~g['blocked'])*r>.46)
        counts=np.bincount(labels[core]);counts[0]=0;regions=np.flatnonzero(counts*r*r>=.65)
        coverage=np.bincount(labels[initial&cleared&(clearance>.46)])
        retained=[int(k) for k in regions if k<len(coverage) and coverage[k]*r*r>=.15]
        d['layout_topology']={'meaningful_initial_regions':len(regions),'covered_initial_regions':retained,'initial_region_areas_m2':{str(int(k)):float(counts[k]*r*r) for k in regions},'required_task_region_pairs':{f'{x}-{y}':count for (x,y),count in pairs.items()},'minimum_region_core_area_m2':.65,'minimum_endpoint_space_per_retained_region_m2':.15,'distinct_witness_objects':len(witness_objects)}
        stages=[]
        for name,parked in [('scene.usda',False),('cleared_scene.usda',True),('physics_only.usdc',False),('physics_parked.usdc',True)]:
            target=dest/name
            layer=Sdf.Layer.CreateAnonymous('adjusted.usda');layer.TransferContent(Sdf.Layer.FindOrOpen(str(a.source/sid/name)))
            assert np.allclose(layer.GetAttributeAtPath('/World/Environment.xformOp:scale').default,[.012]*3)
            for o in items:
                path='/World/Objects/'+o['instance_id']
                attr=layer.GetAttributeAtPath(path+'.xformOp:translate:benchmark');attr.default=type(attr.default)(*o['parking_position_m' if parked else 'position_m'])
                layer.GetAttributeAtPath(path+'.xformOp:rotateZ:benchmark').default=float(o['yaw_deg'])
            if target.exists():
                same=layer.ExportToString()==Sdf.Layer.FindOrOpen(str(target)).ExportToString()
                if not same:
                    assert a.replace_unfrozen and not (a.out/'manifest.json').exists(),(sid,name,'refusing to replace a frozen or unapproved materialized layout')
                    history=a.out/'validation_history'/sid;history.mkdir(parents=True,exist_ok=True)
                    oldhash=sha(target)[:12]
                    shutil.copy2(target,history/(oldhash+'-'+name))
                    if (dest/'episodes.json').exists():shutil.copy2(dest/'episodes.json',history/(oldhash+'-episodes.json'))
                    if name in ('physics_only.usdc','physics_parked.usdc'):
                        stem='physics_parked_smoke' if parked else 'physics_smoke'
                        for suffix in ('.json','.log'):
                            stale=dest/(stem+suffix)
                            if stale.exists():shutil.move(str(stale),str(history/(oldhash+'-'+stale.name)))
                    layer.Export(str(target))
            else:layer.Export(str(target))
            stages.append({'file':name,'object_transforms_match':True,'environment_scale':[.012]*3})
        d.update(revision='multiobject-environment-s120-adjusted-20261210',physics_validation='pending_adjusted_layout',robot_rollout_validated=False)
        if all((dest/name).exists() for name in ('physics_smoke.json','physics_parked_smoke.json')):
            d['physics_validation']='passed_initial_and_parked_passive_settling' if all(json.loads((dest/name).read_text())['passed'] for name in ('physics_smoke.json','physics_parked_smoke.json')) else 'failed_passive_settling'
        d['scaling']['layout_adjustment']='Original three object instances retained; XY/yaw and task endpoints resampled under original strict connectivity and diversity constraints.'
        report={'scene':sid,'tasks':checks,'object_fit':fits,'stages':stages,'required_initial_region_pairs':sorted(pairs),'passed':all(t['passed'] for t in checks) and all(f['static_fit'] and f['pairwise_fit'] for f in fits),'scope':'Independent geometric audit; not robot execution'}
        write(dest/'episodes.json',d);np.savez_compressed(dest/'evaluation_grid.npz',**g);write(dest/'scaling_validation.json',report);reports.append(report)
        print(sid,'audited',report['passed'],flush=True)
    reports=[json.loads(p.read_text()) for p in sorted(a.out.glob('S*/scaling_validation.json'))]
    flat=[t for row in reports for t in row['tasks']]
    write(a.out/'scaling_validation.json',{'passed':len(reports)==10 and all(x['passed'] for x in reports),'scenes':reports,'task_count':len(flat),'class_preserved_count':sum(t['class_preserved'] for t in flat),'start_rotation_clear_count':sum(t['rotation_radius_0_44_clear'] for t in flat)})

if __name__=='__main__':main()
