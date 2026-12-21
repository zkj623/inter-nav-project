"""Build GRScenes v1-test without editing the frozen multi-object v1 inputs."""
import argparse, csv, itertools, json, os, runpy, shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra
from pxr import Usd, Sdf, Gf
import upgrade_connectivity as u
from scale_multiobject import sha

HERE = Path(__file__).resolve().parent
ID = 'basket_woven'
R = u.R = .03
REV = 'grscenes-interaction-benchmark-v1-test'
LAYERS = ['scene.usda','cleared_scene.usda','physics_only.usdc','physics_parked.usdc']

def load(path):
    return json.loads(path.read_text())

def save(path, data):
    u.dump(path, data)

def place(d, g, spec, template):
    """Replay the fixed set of cells selected by connectivity and PhysX tests."""
    assert len(spec['objects'])==len(d['objects'])==3
    items=[]
    for row,prior in zip(spec['objects'],d['objects']):
        assert row['instance_id']==prior['instance_id']
        o={**template,**row}
        for pose,cell in [('position_m','cell'),('parking_position_m','parking_cell')]:
            o[pose]=[*(g['origin']+np.array(o[cell][::-1])*R),.015]
        items.append(o)
    return items

def states(g,items,kernels):
    assert float(g['resolution'])==R
    g['nominal']=u.largest(nd.distance_transform_edt(~g['blocked'])*R>=.36)
    g['optimistic']=nd.distance_transform_edt(~g['base_blocked'])*R>=.25
    g['initial_nominal']=u.nav_with(g['nominal'],items,kernels,'nominal')
    g['initial_optimistic']=u.nav_with(g['optimistic'],items,kernels,'optimistic')
    g['cleared_nominal']=u.largest(u.nav_with(g['nominal'],items,kernels,'nominal',range(3)))
    return {ss:nd.label(u.nav_with(g['optimistic'],items,kernels,'optimistic',ss),u.STRUCT)[0]
            for n in range(4) for ss in itertools.combinations(range(3),n)}

def setup(src,model):
    old = load(src/'S04/episodes.json')['objects'][2]
    assert old['asset_id']==ID
    template = {k:old[k] for k in ('asset_id','name','dimensions_m','mass_kg','static_friction','dynamic_friction')}
    kernels = {}
    for angle in {o['yaw_deg'] for scene in load(HERE/'basket_test/layout.json')['scenes'].values() for o in scene['objects']}:
        k = u.asset_kernels(model/'object_assets/basket_woven.npz',angle)
        kernels[ID,angle]=k
    return template,kernels

def overlay(src, dest, items, model):
    for name in LAYERS:
        physical = name.endswith('.usdc')
        parked = name in ('cleared_scene.usda','physics_parked.usdc')
        key = 'parking_position_m' if parked else 'position_m'
        asset = (dest.parent/'physics_assets' if physical else model/'object_assets')/'basket_woven.usdc'
        base = Sdf.Layer.FindOrOpen(str(src/name))
        layer = Sdf.Layer.CreateAnonymous('basket.usda')
        layer.TransferContent(base)
        env = layer.GetPrimAtPath('/World/Environment')
        assert np.allclose(env.attributes['xformOp:scale'].default,[.012]*3)
        ref, = env.referenceList.prependedItems
        path = (src/ref.assetPath).resolve()
        assert path.is_file(),path
        env.referenceList.prependedItems = [Sdf.Reference(os.path.relpath(path,dest),ref.primPath)]
        for o in items:
            prim = layer.GetPrimAtPath('/World/Objects/'+o['instance_id'])
            prim.referenceList.prependedItems = [Sdf.Reference(os.path.relpath(asset,dest))]
            prim.attributes['xformOp:translate:benchmark'].default=Gf.Vec3d(*o[key])
            prim.attributes['xformOp:rotateZ:benchmark'].default=float(o['yaw_deg'])
        assert layer.Export(str(dest/name))
        check = Sdf.Layer.FindOrOpen(str(dest/name))
        for o in items:
            prim=check.GetPrimAtPath('/World/Objects/'+o['instance_id'])
            ref, = prim.referenceList.prependedItems
            assert (dest/ref.assetPath).resolve()==asset.resolve()
            assert np.allclose(prim.attributes['xformOp:translate:benchmark'].default,o[key])
            assert prim.attributes['xformOp:rotateZ:benchmark'].default==o['yaw_deg']

def build(src, model, out):
    spec=load(HERE/'basket_test/layout.json')
    for path in [src/'physics_assets/basket_woven.usdc',model/'object_assets/basket_woven.npz',model/'object_assets/basket_woven.usdc']:
        assert sha(path)==spec['assets'][path.parent.name+'/'+path.name],path
    template,K=setup(src,model)
    out.mkdir(parents=True,exist_ok=False)
    (out/'physics_assets').mkdir()
    shutil.copy2(src/'physics_assets/basket_woven.usdc',out/'physics_assets/basket_woven.usdc')
    cat=load(src/'object_catalog.json')
    record,=[x for x in cat['objects'] if x['asset']==ID]
    save(out/'object_catalog.json',dict(version=REV,scope='one rigid basket, three instances per scene',active_assets=[ID],objects=[record]))
    for ep in sorted(src.glob('S*/episodes.json')):
        d=load(ep)
        dest=out/d['id']
        dest.mkdir()
        g=dict(np.load(ep.parent/'evaluation_grid.npz'))
        if d['id']=='S06':
            t=d['tasks'][3]
            assert t['id']=='S06-T04' and t['start_cell']==[186,87]
            t['start_cell']=[179,87]
            t['start_position_m']=[*(g['origin']+np.array([87,179])*R),0.]
        scene=spec['scenes'][d['id']]
        for name,digest in scene['inputs'].items():
            assert sha(ep.parent/name)==digest,(ep,name)
        items=place(d,g,scene,template)
        labels=states(g,items,K)
        overlay(ep.parent,dest,items,model)
        d.update(objects=items,version='v1-test',revision=REV,robot_rollout_validated=False,
                 physics_validation='pending',scaling=dict(source_episode_sha256=sha(ep),layout_adjustment='single rigid basket'))
        for key in ['endpoint_repair','layout_topology','task_diversity','long_route_sampling']:
            d.pop(key,None)
        audit(d,g,labels,K,src,dest)
        save(dest/'episodes.json',d)
        np.savez_compressed(dest/'evaluation_grid.npz',**g)
        print(d['id'],'built',flush=True)

def shortest(graph, start, goal):
    mat,cells,index=graph
    a,b=int(index[start]),int(index[goal])
    if min(a,b)<0:
        return None,None
    dist,pred=dijkstra(mat,indices=a,return_predecessors=True)
    if not np.isfinite(dist[b]):
        return None,None
    return float(dist[b]),u.route(cells,pred,a,b)

def audit(d,g,labels,K,src,dest):
    from collections import Counter
    items=d['objects']
    occupied=g['blocked'].copy()
    for ss in labels:
        used=g['blocked'].copy()
        for i,o in enumerate(items):
            cell=o['parking_cell' if i in ss else 'cell']
            k=K[ID,o['yaw_deg']]
            mask=u.stamp(used.shape,k['fit'],cell)
            assert mask.sum()==k['fit'].sum() and not (mask&used).any()
            used |= mask
            if not ss:
                occupied |= u.stamp(used.shape,k['full'],cell)
    clearance=nd.distance_transform_edt(~occupied)*R
    graphs={key:u.graph(g[key]) for key in ['initial_nominal','cleared_nominal','nominal']}
    checks=[]
    pairs=Counter()
    previous=load(src/d['id']/'episodes.json')
    band=previous['task_diversity']['length_band_thresholds_m']
    comp=labels[()]
    for t,old in zip(d['tasks'],previous['tasks']):
        a,b=tuple(t['start_cell']),tuple(t['goal_cell'])
        required=t['class']=='interaction_required'
        for c,field in [(a,'start_position_m'),(b,'goal_position_m')]:
            assert np.allclose(t[field][:2],g['origin']+np.array(c[::-1])*R)
            assert clearance[c]>.44,(t['id'],field,clearance[c])
        w=[ss for ss,l in labels.items() if l[a] and l[a]==l[b]]
        assert w and len(w[0])==old['minimum_relocations_in_optimistic_model'],(t['id'],w)
        gap=float(np.linalg.norm(np.argwhere(comp==comp[a])-b,axis=1).min()*R)
        init,ri=shortest(graphs['initial_nominal'],a,b)
        clear,rc=shortest(graphs['cleared_nominal'],a,b)
        assert clear is not None,(t['id'],'parked disconnected')
        if required:
            assert init is None and gap>.5 and w[0] and comp[a] and comp[b],(t['id'],gap)
            pairs['-'.join(map(str,sorted((comp[a],comp[b]))))]+=1
            length,route=clear,rc
        else:
            absent,_=shortest(graphs['nominal'],a,b)
            assert not w[0] and init and abs(init-absent)<1e-7,(t['id'],init,absent)
            length,route=init,ri
        assert length>=5,(t['id'],length)
        xy=g['origin']+route[:,::-1]*R
        assert abs(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()-length)<1e-7
        t.update(initial_start_component=int(comp[a]),initial_goal_component=int(comp[b]),
                 initial_optimistic_connected=not bool(w[0]),optimistic_relocation_subset=list(w[0]),
                 minimum_relocations_in_optimistic_model=len(w[0]),cleared_route_length_m=length,
                 reference_route_xy_m=xy.tolist(),scaled_geometry_passed=True,
                 reference_state='all_objects_parked' if required else 'initial_layout',
                 validation='basket geometry verified; robot execution untested',
                 length_band='short' if length<=band['short_max'] else 'medium' if length<=band['medium_max'] else 'long')
        checks.append(dict(task=t['id'],passed=True,reference_length_m=length,
                     start_clearance_m=clearance[a],goal_clearance_m=clearance[b],
                     nearest_initial_reachable_goal_distance_m=gap,initial_route_length_m=init,
                     all_parked_route_length_m=clear,minimum_parked_subsets=[list(x) for x in w if len(x)==len(w[0])]))
    ends=[tuple(t[f+'_cell']) for f in ['start','goal'] for t in d['tasks']]
    d['layout_topology']=dict(task_component_count=len({int(comp[c]) for c in ends}),required_task_region_pairs=dict(pairs))
    d['task_diversity']=dict(unique_endpoint_positions=len(set(ends)),length_band_counts=dict(Counter(t['length_band'] for t in d['tasks'])),
                             length_band_thresholds_m=band)
    save(dest/'basket_validation.json',dict(scene=d['id'],passed=True,tasks=checks,
         valid_parking_subsets=len(labels),scope='grid and USD layer checks, not robot manipulation'))

def freeze(out,evaluator):
    import collections
    ev=runpy.run_path(str(evaluator))
    paths=sorted(out.glob('S*/episodes.json'))
    assert len(paths)==10 and not (out/'manifest.json').exists()
    reports=[]
    scenes=[]
    geometry=[]
    for ep in paths:
        d=load(ep)
        assert d['revision']==REV and [o['asset_id'] for o in d['objects']]==[ID]*3
        for stem,state in [('physics_only','initial'),('physics_parked','parked')]:
            report=load(ep.parent/('physics_smoke.json' if state=='initial' else 'physics_parked_smoke.json'))
            assert report['stage_sha256']==sha(ep.parent/(stem+'.usdc'))
            assert report['passed'] and report['steps']==240 and report['state']==state and report['scene']==d['id']
            assert len(report['objects'])==3
            for o,r in zip(d['objects'],report['objects']):
                assert o['instance_id']==r['instance_id'] and r['passed']
                assert o['position_m' if state=='initial' else 'parking_position_m']==r['initial_position']
            reports.append(report)
        geometry.append(load(ep.parent/'basket_validation.json'))
        d['physics_validation']='passed_initial_and_parked_passive_settling'
        save(ep,d)
        scenes.append(d)
    tasks=[t for d in scenes for t in d['tasks']]
    required=[t for t in tasks if t['class']=='interaction_required']
    assert len(tasks)==100 and len(required)==80 and len(set(t['id'] for t in tasks))==100
    assert all(g['passed'] for g in geometry)
    save(out/'physics_validation.json',dict(passed=True,reports=reports))
    lengths=[t['cleared_route_length_m'] for t in required]
    save(out/'geometry_validation.json',dict(passed=True,scenes=geometry,
         required_path_range_m=[min(lengths),max(lengths)],multi_relocation_tasks=sum(t['minimum_relocations_in_optimistic_model']>=2 for t in required)))
    with (out/'tasks.csv').open('w',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['task','class','reference_length_m','geometry_passed','min_relocations','one_minimal_subset'])
        for t in tasks:
            w.writerow([t['id'],t['class'],t['cleared_route_length_m'],True,t['minimum_relocations_in_optimistic_model'],
                        ' '.join('O%02d'%(i+1) for i in t['optimistic_relocation_subset'])])
    m=ev['freeze_manifest'](paths)
    ev['validate_manifest'](m)
    save(out/'manifest.json',m)
    protocol=dict(name=REV,runtime=str(out),manifest=str(out/'manifest.json'),manifest_sha256=sha(out/'manifest.json'),
                  evaluator_source=str(evaluator),evaluator_sha256=sha(evaluator),evaluator_validate_manifest_passed=True,
                  environment_xyz_scale=1.2,objects_geometry_scale=1.,robot_geometry_scale=1.,resolution_m=R,
                  scene_count=len(paths),task_count=len(tasks),interaction_required=len(required),no_interaction_optimal=20,
                  minimum_relocation_histogram=dict(collections.Counter(t['minimum_relocations_in_optimistic_model'] for t in tasks)),
                  class_preserved=True,passive_settling_passed=True,robot_rollout_validated=False,
                  scope='single rigid basket, framework debugging only; no in-scene grasp or transport claim',evaluation=m['protocol'])
    save(out/'protocol.json',protocol)
    viewer(out)
    from basket_starters import shortlist
    shortlist(out)
    shutil.copy2(HERE/'BASKET_V1_TEST.md',out/'README.md')
    save(out/'v1-test-inputs.json',{p.parent.name:{name:sha(p.parent/name) for name in ['episodes.json','physics_only.usdc']} for p in paths})
    # The SHA inventory excludes itself.
    save(out/'runtime_files_sha256.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='runtime_files_sha256.json'})

def main():
    if not __debug__:
        raise RuntimeError('Run without -O so all benchmark checks are enabled')
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    build_cli=sub.add_parser('build')
    final_cli=sub.add_parser('freeze')
    for c in [build_cli,final_cli]:
        c.add_argument('--out',type=Path,required=True)
    build_cli.add_argument('--source',type=Path,required=True)
    build_cli.add_argument('--model',type=Path,required=True)
    final_cli.add_argument('--evaluator',type=Path,required=True)
    a=cli.parse_args()
    if a.mode=='build':
        build(a.source.resolve(),a.model.resolve(),a.out.resolve())
    else:
        freeze(a.out.resolve(),a.evaluator.resolve())

def viewer(out):
    import base64
    from PIL import Image
    palette = np.array([[146,189,215],[172,203,157],[238,200,155],[196,174,222],[118,192,186],[231,162,166]])
    scenes=[]
    for ep in sorted(out.glob('S*/episodes.json')):
        d=load(ep)
        g=dict(np.load(ep.parent/'evaluation_grid.npz'))
        h,w=g['floor'].shape
        rgb=np.full((h,w,3),246,dtype=np.uint8)
        rgb[g['floor']]=[221,228,225]
        rgb[g['floor']&g['blocked']]=[78,95,100]
        rgb[g['nominal']]=[255,255,250]
        labels,n=nd.label(g['initial_optimistic'],u.STRUCT)
        colored=rgb.copy()
        for j in range(1,n+1):
            colored[labels==j]=palette[(j-1)%len(palette)]
        Image.fromarray(rgb).save(ep.parent/'map.png')
        Image.fromarray(colored).save(ep.parent/'connectivity.png')
        d['map']=dict(width=w,height=h,origin=g['origin'].tolist(),resolution=R)
        scenes.append(d)
    save(out/'viewer_data.json',dict(version=REV,scenes=scenes))
    for d in scenes:
        for key,name in [('image','map.png'),('regions','connectivity.png')]:
            d[key]=base64.b64encode((out/d['id']/name).read_bytes()).decode('ascii')
        for t in d['tasks']:
            t['reference_route_xy_m']=np.round(t['reference_route_xy_m'],4).tolist()
    payload=json.dumps(scenes,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    html=(HERE/'basket_test/viewer.html').read_text().replace('__PAYLOAD__',payload)
    (out/'index.html').write_text(html,encoding='utf-8')

if __name__=='__main__':
    main()
