"""Audit transformations and freeze evaluator-compatible manifests without hiding failed geometry.

Failed revisions receive candidate_manifest.json, never a release manifest.json.
"""
import argparse, copy, csv, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from pxr import Usd, Sdf  # Load USD's shared-library dependencies before opening Sdf files.

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--evaluator',type=Path,required=True);ap.add_argument('--audit-only',action='store_true');a=ap.parse_args();r=a.out
    snapshot=json.loads((r/'source_snapshot.json').read_text());source=Path(snapshot['root'])
    unchanged=all((source/n).is_file() and sha(source/n)==digest for n,digest in snapshot['files'].items())
    assert unchanged,'Original 1.00x runtime was changed'
    scaled=json.loads((r/'scaled_source_snapshot.json').read_text());scaled_root=Path(scaled['root'])
    assert all(sha(scaled_root/n)==h for n,h in scaled['files'].items()),'Pure-scaled candidate changed'
    stage_hashes={str(p.relative_to(r)):sha(p) for pattern in
        ('S*/scene.usda','S*/cleared_scene.usda','S*/physics_only.usdc','S*/physics_parked.usdc') for p in r.glob(pattern)}
    poses={ep.parent.name:[{k:o[k] for k in ('instance_id','asset_id','position_m','parking_position_m','yaw_deg')} for o in json.loads(ep.read_text())['objects']] for ep in sorted(r.glob('S*/episodes.json'))}
    pose_digest=hashlib.sha256(json.dumps(poses,sort_keys=True).encode()).hexdigest()
    audit_path=r/'transformation_audit.json'
    cached=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    reuse=cached.get('passed') is True and cached.get('stage_sha256')==stage_hashes and cached.get('object_pose_sha256')==pose_digest
    checks=list(cached['stage_checks']) if reuse else [];rows=[]
    for ep in sorted(r.glob('S*/episodes.json')):
        d=json.loads(ep.read_text());old=json.loads((source/ep.parent.name/'episodes.json').read_text())
        def coordinates(v,w):return bool(np.allclose(v[:2],np.array(w[:2])*1.2) and v[2:]==w[2:])
        assert len(d['objects'])==len(old['objects']) and len(d['tasks'])==len(old['tasks'])
        for o,orig in zip(d['objects'],old['objects']):
            assert all(o[k]==orig[k] for k in ['asset_id','instance_id','dimensions_m','mass_kg','static_friction','dynamic_friction'])
            assert all(o[k][2:]==orig[k][2:] for k in ('position_m','parking_position_m'))
        for task,orig in zip(d['tasks'],old['tasks']):
            assert task['id']==orig['id'] and task['class']==orig['class']
            assert all(task[k][2:]==orig[k][2:] for k in ('start_position_m','goal_position_m'))
            route=np.asarray(task['reference_route_xy_m']);measured=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
            assert abs(measured-task['cleared_route_length_m'])<1e-6
            rows.append({'task':task['id'],'class':task['class'],'reference_length_m':task['cleared_route_length_m'],'geometry_passed':task['scaled_geometry_passed']})
        for name,parked in [('scene.usda',False),('physics_only.usdc',False),('cleared_scene.usda',True),('physics_parked.usdc',True)]:
            if reuse:continue
            # Compare complete authored layers after reversing only the allowed
            # changes. Equal reference arcs plus identical referenced object
            # assets preserve all composed object geometry/physics properties.
            layer=Sdf.Layer.FindOrOpen(str(ep.parent/name))
            previous=Sdf.Layer.FindOrOpen(str(source/ep.parent.name/name))
            normalized=Sdf.Layer.CreateAnonymous('normalized.usda');normalized.TransferContent(layer)
            path='/World/Environment.xformOp:scale'
            scale=normalized.GetAttributeAtPath(path)
            assert scale is not None and np.allclose(scale.default,[.012]*3)
            oldscale=previous.GetAttributeAtPath(path)
            if oldscale is None:
                normalized.GetPrimAtPath('/World/Environment').RemoveProperty(scale)
            else:scale.default=oldscale.default
            for o in d['objects']:
                path='/World/Objects/'+o['instance_id']+'.xformOp:translate:benchmark'
                attr=normalized.GetAttributeAtPath(path)
                assert np.allclose(attr.default,o['parking_position_m' if parked else 'position_m'])
                attr.default=previous.GetAttributeAtPath(path).default
                rotation='/World/Objects/'+o['instance_id']+'.xformOp:rotateZ:benchmark'
                yaw=normalized.GetAttributeAtPath(rotation)
                assert abs(float(yaw.default)-o['yaw_deg'])<1e-6
                yaw.default=previous.GetAttributeAtPath(rotation).default
            assert normalized.ExportToString()==previous.ExportToString(),(d['id'],name,'unexpected USD edit')
            checks.append({'scene':d['id'],'stage':name,'environment_scale':.012,'object_composed_attributes_unchanged_except_xy_yaw':True})
        print(d['id'],'transform and task contracts verified',flush=True)
    audit={'passed':True,'original_source_unchanged':unchanged,'original_files_checked':len(snapshot['files']),'stage_checks':checks,
           'task_count':len(rows),'stage_sha256':stage_hashes,'object_pose_sha256':pose_digest,'scope':'transform, asset-property and route-length consistency; not benchmark class validity'}
    for asset in (r/'physics_assets').glob('*'):
        if asset.is_file():assert sha(asset)==sha(source/'physics_assets'/asset.name),'Changed physics asset '+asset.name
    write(r/'transformation_audit.json',audit)
    with (r/'tasks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    if a.audit_only:return
    spec=importlib.util.spec_from_file_location('frozen_evaluator',a.evaluator);ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
    manifest=ev.freeze_manifest(sorted(r.glob('S*/episodes.json')));ev.validate_manifest(manifest)
    bad=copy.deepcopy(manifest);bad['tasks'][0]['reference_length_m']+=.01
    try:ev.validate_manifest(bad)
    except ValueError:tamper_rejected=True
    else:raise AssertionError('Evaluator accepted a tampered manifest')
    geo=json.loads((r/'scaling_validation.json').read_text());physics=json.loads((r/'physics_validation.json').read_text())
    authored=[];physical_gpus=set()
    for ep in sorted(r.glob('S*/episodes.json')):
        scene=json.loads(ep.read_text())
        for name,field in [('physics_smoke.json','position_m'),('physics_parked_smoke.json','parking_position_m')]:
            report=ep.parent/name
            if not report.exists():raise FileNotFoundError(report)
            data=json.loads(report.read_text())
            stage_name='physics_parked.usdc' if field=='parking_position_m' else 'physics_only.usdc'
            assert data['input_stage_sha256']==sha(ep.parent/stage_name),'Stale physical evidence'
            physical_gpus.add(data['physical_gpu']);assert data['physical_gpu'] in range(5)
            assert data['steps']==240 and abs(data['physics_dt']-1/120)<1e-12
            if len(data['objects'])!=len(scene['objects']):raise ValueError('Physics object count mismatch')
            for obj,measured in zip(scene['objects'],data['objects']):
                assert obj['asset_id']==measured['asset_id']
                initial=np.asarray(obj[field]);final=np.asarray(measured['final_position']);reset=np.asarray(measured['initial_position'])
                delta=final-initial
                passed=bool(np.isfinite(final).all() and np.linalg.norm(delta[:2])<.25 and abs(delta[2])<.2
                    and np.linalg.norm((reset-initial)[:2])<.25 and measured['passed'])
                authored.append({'scene':scene['id'],'object':obj['instance_id'],'state':field,
                    'reset_xy_drift_m':float(np.linalg.norm((reset-initial)[:2])),
                    'final_xy_drift_from_authored_m':float(np.linalg.norm(delta[:2])),
                    'final_z_change_from_authored_m':float(delta[2]),'passed':passed})
    write(r/'physics_authored_pose_audit.json',{'passed':all(x['passed'] for x in authored),
        'checks':authored,'scope':'Also compare final and reset poses to authored placement, so world.reset cannot hide a large initial correction'})
    assert len(authored)==60,'Expected 30 objects in two states'
    ready=bool(geo['passed'] and physics['passed'] and all(x['passed'] for x in authored))
    filename='manifest.json' if ready else 'candidate_manifest.json'
    obsolete=r/('candidate_manifest.json' if ready else 'manifest.json')
    if obsolete.exists():obsolete.unlink()
    write(r/filename,manifest)
    page=r/'index.html'
    if page.exists():
        html=page.read_text()
        import re
        html=re.sub(r'<!-- SCALE_STATUS_BEGIN -->.*?<!-- SCALE_STATUS_END -->','',html,flags=re.S)
        failed=sum(not t['class_preserved'] for scene in geo['scenes'] for t in scene['tasks'])
        message=('Scaled revision passed geometric and initial and parked object-settling checks; robot rollouts remain unvalidated.' if ready else
            f'VALIDATION CANDIDATE — NOT A QUALIFIED RELEASE. {failed} task classes fail the original geometric criterion. See scaling_validation.json and protocol.json. Robot rollouts remain unvalidated.')
        banner='<!-- SCALE_STATUS_BEGIN --><div style="padding:14px;background:#fff0cc;color:#602600;font-weight:bold">'+message+'</div><!-- SCALE_STATUS_END -->'
        html=re.sub(r'(<body[^>]*>)',lambda m:m.group(1)+banner,html,count=1)
        page.write_text(html)
    files={str(p.relative_to(r)):sha(p) for p in sorted(r.rglob('*')) if p.is_file() and p.suffix not in ('.log',) and p.name not in ('protocol.json','runtime_files_sha256.json')}
    write(r/'runtime_files_sha256.json',files)
    write(r/'protocol.json',{'name':'GRScenes multiobject 1.20x environment with adjusted layouts','runtime':str(r),
        'release_ready':ready,'release_ready_scope':'dataset geometric and passive-object checks only; robot start/navigation/manipulation unvalidated','status':'geometric_and_initial_parked_passive_checks_passed' if ready else 'candidate_failed_validation_not_for_benchmark_comparison',
        'source_runtime':str(source),'environment_xyz_scale':1.2,'objects_geometry_scale':1.0,'robot_geometry_scale':1.0,
        'object_and_task_xy_policy':'resampled after environment scaling to restore strict benchmark constraints','z_unchanged':True,'resolution_m':.03,
        'manifest':str(r/filename),'manifest_sha256':manifest['manifest_sha256'],'evaluator_source':str(a.evaluator),
        'evaluator_sha256':sha(a.evaluator),'evaluator_validate_manifest_passed':True,'tampered_manifest_rejected':tamper_rejected,
        'benchmark_source_commit':'cef293f788b42ff0a445ecab5d6e94718cd6578f',
        'revision_script_sha256':{name:sha(Path(__file__).with_name(name)) for name in
            ('adjust_scaled_layouts.py','design_scaled_layout.py','diversify_tasks_adjusted.py','build_adjusted_runtime.py','validate_adjusted_physics.py','freeze_adjusted_revision.py','repair_scaled_parking.py','smoke.py')},
        'runtime_hash_list_sha256':sha(r/'runtime_files_sha256.json'),'physical_gpu_used':sorted(physical_gpus),'forbidden_gpus':[5,6,7],
        'geometry_passed':geo['passed'],'initial_and_parked_passive_settling_passed':physics['passed'],
        'authored_pose_audit_passed':all(x['passed'] for x in authored),
        'robot_start_stability_validated':False,'robot_navigation_manipulation_validated':False,
        'reference_semantics':'New shortest raster paths: required tasks all-parked state; controls initial state. Not optimal joint manipulation/navigation paths.',
        'class_semantics':'80 strict interaction-required and 20 no-interaction-optimal tasks; original class IDs retained, endpoints resampled. Failures explicit in scaling_validation.json.'})
    print(json.dumps({'release_ready':ready,'release_ready_scope':'dataset geometric and passive-object checks only; robot start/navigation/manipulation unvalidated','manifest':filename,'tasks':len(rows),'transform_checks':len(checks),'original_source_unchanged':unchanged}),flush=True)

if __name__=='__main__':main()
