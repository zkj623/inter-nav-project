"""Build a separate 1.20x environment / metric-size-object benchmark revision.

No robot rollout is implied by the geometric audit. Source fixtures are read-only.
"""
import argparse, copy, hashlib, itertools, json, math, shutil
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.sparse.csgraph import dijkstra
from pxr import Usd, UsdGeom, Gf
import scan
import upgrade_connectivity as uc

def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist()), encoding='utf-8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def triangles(mesh, v):
    counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get()); ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if np.all(counts==3): return v[ids.reshape(-1,3)]
    result=[]; offset=0
    for n in counts:
        q=ids[offset:offset+n];offset+=n
        result.extend((q[0],q[k],q[k+1]) for k in range(1,n-1))
    return v[np.asarray(result,dtype=int)]

def raster_static(source, shape, origin, resolution, scale):
    stage=Usd.Stage.Open(str(source)); floor=np.zeros(shape,np.uint8)
    full=np.zeros(shape,np.uint8);base=np.zeros(shape,np.uint8); added=[]
    def paint(mask, tri):
        for polygon in np.rint((tri[:,:,:2]-origin)/resolution).astype(np.int32):
            cv2.fillConvexPoly(mask,polygon,1)
    for prim,mesh,v in scan.meshes(stage):
        v=v*scale;name=str(prim.GetPath());tri=triangles(mesh,v)
        if not len(tri):continue
        lo=tri[:,:,2].min(1);hi=tri[:,:,2].max(1)
        if '/Meshes/Base/' in name:
            normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            cos=np.abs(normal[:,2])/np.maximum(np.linalg.norm(normal,axis=1),1e-12)
            keep=(lo>=-.04)&(hi<=.04)&(cos>=.98)
            if keep.any():
                paint(floor,tri[keep]);added.append(name)
        if '/ground/' in name or '/ceiling/' in name:continue
        paint(full,tri[(hi>.12)&(lo<1.8)])
        paint(base,tri[(hi>.12)&(lo<.4)])
    return floor.astype(bool),full.astype(bool),base.astype(bool),added

def set_stage(source, dest, objects, parked):
    shutil.copy2(source,dest)
    stage=Usd.Stage.Open(str(dest));env=stage.GetPrimAtPath('/World/Environment')
    attr=env.GetAttribute('xformOp:scale');value=attr.Get()
    if value is None: raise ValueError('Environment has no composed scale: '+str(source))
    if not np.allclose(value,[.01]*3):raise ValueError(('unexpected source scale',str(source),value))
    attr.Set(type(value)(.012,.012,.012))
    for o in objects:
        prim=stage.GetPrimAtPath('/World/Objects/'+o['instance_id'])
        xf=UsdGeom.Xformable(prim)
        if any(op.GetOpType()==UsdGeom.XformOp.TypeScale for op in xf.GetOrderedXformOps()):
            raise ValueError('Object scale op present')
        attr=prim.GetAttribute('xformOp:translate:benchmark');v=attr.Get()
        attr.Set(type(v)(*o['parking_position_m' if parked else 'position_m']))
    stage.GetRootLayer().Save()
    return {'file':dest.name,'environment_scale':list(env.GetAttribute('xformOp:scale').Get()),
            'object_transforms_match':all(np.allclose(stage.GetPrimAtPath('/World/Objects/'+o['instance_id']).GetAttribute('xformOp:translate:benchmark').Get(),o['parking_position_m' if parked else 'position_m']) for o in objects)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--home',type=Path,required=True);ap.add_argument('--objects',type=Path,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    assert a.source.resolve()!=a.out.resolve()
    if a.out.exists() and not a.resume:raise FileExistsError(a.out)
    a.out.mkdir(exist_ok=True);s=1.2;res=.03;uc.R=res
    if not (a.out/'source_snapshot.json').exists():
        write(a.out/'source_snapshot.json',{'root':str(a.source),'files':{str(p.relative_to(a.source)):sha(p) for p in a.source.rglob('*') if p.is_file()}})
    if not (a.out/'physics_assets').exists():shutil.copytree(a.source/'physics_assets',a.out/'physics_assets')
    shutil.copy2(a.source/'object_catalog.json',a.out/'object_catalog.json')
    reports=[];alltasks=[]
    for ep in sorted(a.source.glob('S*/episodes.json')):
        out=a.out/ep.parent.name;out.mkdir(exist_ok=True);reportfile=out/'scaling_validation.json'
        if a.resume and reportfile.exists():
            reports.append(json.loads(reportfile.read_text()));alltasks+=json.loads((out/'episodes.json').read_text())['tasks'];continue
        d=json.loads(ep.read_text());old=copy.deepcopy(d);g=np.load(ep.parent/'evaluation_grid.npz')
        origin=g['origin']*s;shape=g['floor'].shape
        print(d['id'],'rasterizing 1.20x static geometry',flush=True)
        floor,obstacle,base,meshes=raster_static(a.home/d['scene'],shape,origin,res,s)
        blocked=~floor|obstacle;baseblocked=~floor|base
        nominal=ndi.distance_transform_edt(~blocked)*res>=.36
        optimistic=ndi.distance_transform_edt(~baseblocked)*res>=.25
        def cell(xy):return np.rint((np.asarray(xy[:2])-origin)[::-1]/res).astype(int).tolist()
        def scaled(v):return [float(v[0]*s),float(v[1]*s),*v[2:]]
        d.update(revision='multiobject-environment-s120-20261210',grid_resolution_m=res,
            environment_scale=1.2,object_geometry_scale=1.0,robot_geometry_scale=1.0,
            physics_validation='not_run_for_scaled_revision',robot_rollout_validated=False,
            floor_area_m2=float(floor.sum()*res**2),free_area_m2=float((~blocked).sum()*res**2),
            extent_m=(np.array(shape[::-1])*res).tolist(),largest_robot_component_m2=float(uc.largest(nominal).sum()*res**2),
            floor_area_definition='existing architectural Base horizontal triangles within 0.04m of z=0; scaled environment, 0.03m raster',
            scaling={'source_episode_sha256':sha(ep),'reference_lengths':'recomputed on new grids; never multiplied old SPL references',
                     'source_floor_area_m2':old['floor_area_m2'],'source_extent_m':old['extent_m']})
        for k in ('long_route_sampling','endpoint_regions','task_diversity','layout_topology','component_regions','object_connectivity_roles'):
            d.pop(k,None)
        kernels={}
        for o in d['objects']:
            o['position_m']=scaled(o['position_m']);o['parking_position_m']=scaled(o['parking_position_m'])
            o['cell']=cell(o['position_m']);o['parking_cell']=cell(o['parking_position_m'])
            for k in ('regions_before_placement','regions_after_placement','incremental_split_score_m4','cut_score'):o.pop(k,None)
            kernels[o['asset_id'],o['yaw_deg']]=uc.asset_kernels(a.objects/(o['asset_id']+'.npz'),o['yaw_deg'])
        items=d['objects'];initial=uc.nav_with(nominal,items,kernels,'nominal')
        initialopt=uc.nav_with(optimistic,items,kernels,'optimistic')
        cleared=uc.nav_with(nominal,items,kernels,'nominal',range(len(items)))
        labels,_=ndi.label(initialopt,uc.STRUCT)
        occupancy=blocked.copy()
        for o in items:occupancy|=uc.stamp(shape,kernels[o['asset_id'],o['yaw_deg']]['full'],o['cell'])
        clearance=ndi.distance_transform_edt(~occupancy)*res
        staticclear=ndi.distance_transform_edt(~blocked)*res
        subsets=[]
        for n in range(len(items)+1):
            for subset in itertools.combinations(range(len(items)),n):
                ll,_=ndi.label(uc.nav_with(optimistic,items,kernels,'optimistic',subset),uc.STRUCT)
                subsets.append((subset,ll))
        graphs={key:uc.graph(mask) for key,mask in [('cleared',cleared),('initial',initial),('absent',nominal)]}
        checks=[];failures=[]
        for task in d['tasks']:
            task['start_position_m']=scaled(task['start_position_m']);task['goal_position_m']=scaled(task['goal_position_m'])
            task['start_cell']=cell(task['start_position_m']);task['goal_cell']=cell(task['goal_position_m'])
            start=tuple(task['start_cell']);goal=tuple(task['goal_cell'])
            lab=int(labels[start]);connected=lab>0 and lab==int(labels[goal])
            reachable=labels==lab if lab else np.zeros(shape,bool)
            rc=np.argwhere(reachable)
            mindist=float(np.linalg.norm(origin+rc[:,::-1]*res-np.asarray(task['goal_position_m'][:2]),axis=1).min()) if len(rc) else None
            required=not connected and (mindist is None or mindist>task['goal_tolerance_m'])
            task['initial_optimistic_connected']=connected
            witness=None
            for subset,ll in subsets:
                if ll[start] and ll[start]==ll[goal]:witness=list(subset);break
            task['minimum_relocations_in_optimistic_model']=None if witness is None else len(witness)
            task['optimistic_relocation_subset']=witness
            for k in ('initial_start_component','initial_goal_component','initial_start_region','initial_goal_region','start_region','goal_region'):
                task.pop(k,None)
            routes={}
            for key in ('cleared','initial','absent'):
                graph,cells,index=graphs[key];si=int(index[start]);gi=int(index[goal])
                if si<0 or gi<0:routes[key]=(None,None);continue
                distances,pred=dijkstra(graph,indices=si,return_predecessors=True)
                if not np.isfinite(distances[gi]):routes[key]=(None,None);continue
                routes[key]=(float(distances[gi]),uc.route(cells,pred,si,gi))
            key='cleared' if task['class']=='interaction_required' else 'initial'
            length,path=routes[key]
            task['cleared_route_length_m']=length
            task['reference_route_xy_m']=[] if path is None else (origin+path[:,::-1]*res).tolist()
            task['reference_state']='all_objects_parked' if key=='cleared' else 'initial_layout'
            # Initial equal-cost optimum proves no-interaction optimality under the frozen raster model.
            control=(routes['initial'][0] is not None and routes['absent'][0] is not None and abs(routes['initial'][0]-routes['absent'][0])<1e-7)
            classok=required if task['class']=='interaction_required' else control
            check={'task':task['id'],'class':task['class'],'class_preserved':classok,
                'initial_connected':connected,'nearest_initial_reachable_goal_distance_m':mindist,
                'cleared_route_exists':routes['cleared'][0] is not None,'reference_length_m':length,
                'initial_route_length_m':routes['initial'][0],'objects_absent_route_length_m':routes['absent'][0],
                'start_clearance_m':float(clearance[start]),'static_start_clearance_m':float(staticclear[start]),
                'rotation_radius_0_44_clear':bool(clearance[start]>.44),
                'minimum_5m_passed':length is not None and length>=5.0}
            check['passed']=bool(classok and check['cleared_route_exists'] and check['rotation_radius_0_44_clear'] and check['minimum_5m_passed'])
            if not check['passed']:failures.append(task['id'])
            task['validation']='scaled geometric check passed; robot rollout pending' if check['passed'] else 'scaled geometric check failed; see scaling_validation.json'
            task['scaled_geometry_passed']=check['passed'];checks.append(check)
        fits=[]
        for state,field in [('initial','cell'),('parked','parking_cell')]:
            occupied=np.zeros(shape,bool)
            for o in items:
                mask=uc.stamp(shape,kernels[o['asset_id'],o['yaw_deg']]['fit'],o[field])
                fits.append({'state':state,'object':o['instance_id'],'static_fit':not bool((mask&blocked).any()),'pairwise_fit':not bool((mask&occupied).any())});occupied|=mask
        np.savez_compressed(out/'evaluation_grid.npz',floor=floor,blocked=blocked,base_blocked=baseblocked,
            origin=origin,resolution=res,nominal=nominal,optimistic=optimistic,initial_nominal=initial,
            initial_optimistic=initialopt,cleared_nominal=cleared)
        stages=[]
        for parked,name in [(False,'scene.usda'),(True,'cleared_scene.usda'),(False,'physics_only.usdc'),(True,'physics_parked.usdc')]:
            stages.append(set_stage(ep.parent/name,out/name,items,parked))
        report={'scene':d['id'],'tasks':checks,'object_fit':fits,'stages':stages,
            'floor_support_meshes':meshes,'failed_tasks':failures,
            'passed':not failures and all(x['static_fit'] and x['pairwise_fit'] for x in fits),
            'scope':'raster geometry only; 0.44m rotation radius is a screening proxy, not full-body/physics validation'}
        write(out/'episodes.json',d);write(reportfile,report);reports.append(report);alltasks+=d['tasks']
        print(d['id'],'complete; failed tasks:',failures,'object fit:',all(x['static_fit'] and x['pairwise_fit'] for x in fits),flush=True)
    flat=[t for row in reports for t in row['tasks']]
    write(a.out/'scaling_validation.json',{'passed':all(r['passed'] for r in reports),'scenes':reports,
        'task_count':len(flat),'class_preserved_count':sum(t['class_preserved'] for t in flat),
        'start_rotation_clear_count':sum(t['rotation_radius_0_44_clear'] for t in flat),
        'scope':'geometric screen, not robot execution'})
    print('TOTAL',len(flat),'class preserved',sum(t['class_preserved'] for t in flat),'start clear',sum(t['rotation_radius_0_44_clear'] for t in flat),flush=True)

if __name__=='__main__':main()
