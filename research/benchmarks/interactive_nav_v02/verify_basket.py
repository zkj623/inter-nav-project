"""Offline integrity checks on a frozen v1-test runtime. Does not start Isaac."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import numpy as np
from pxr import Usd, Sdf
from basket_grasp import base_pose

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(root,src):
    meta=read(root/'protocol.json')
    evaluator=Path(meta['evaluator_source'])
    assert meta['evaluator_sha256']==sha(evaluator)
    assert meta['manifest_sha256']==sha(root/'manifest.json')
    for rel,digest in read(root/'runtime_files_sha256.json').items():
        assert sha(root/rel)==digest,rel
    paths=sorted(root.glob('S*/episodes.json'))
    assert len(paths)==10
    ev=runpy.run_path(str(evaluator))
    manifest=read(root/'manifest.json')
    ev['validate_manifest'](manifest)
    assert ev['freeze_manifest'](paths)==manifest
    assert len(manifest['tasks'])==100
    assert np.allclose(base_pose(.582480499319254,0,np.pi/2),[0,0,0])
    spec=read(Path(__file__).with_name('basket_test')/'layout.json')
    assert sha(root/'physics_assets/basket_woven.usdc')==spec['assets']['physics_assets/basket_woven.usdc']
    changes=[]
    counts=Counter()
    for ep in paths:
        d=read(ep)
        sid=d['id']
        old=read(src/sid/'episodes.json')
        for file,digest in spec['scenes'][sid]['inputs'].items():
            assert sha(src/sid/file)==digest,(sid,file)
        assert len(d['tasks'])==10 and len(d['objects'])==3
        assert d['physics_validation']=='passed_initial_and_parked_passive_settling'
        for a,b in zip(d['tasks'],old['tasks']):
            for key in ('id','class','start_yaw_rad','goal_position_m','goal_tolerance_m','minimum_relocations_in_optimistic_model'):
                assert a[key]==b[key],(a['id'],key)
            if a['start_position_m']!=b['start_position_m']:
                changes.append(a['id'])
            counts[a['minimum_relocations_in_optimistic_model']]+=1
        for layer,parked in [('scene.usda',False),('physics_only.usdc',False),('cleared_scene.usda',True),('physics_parked.usdc',True)]:
            p=ep.parent/layer
            l=Sdf.Layer.FindOrOpen(str(p))
            if layer.endswith('.usdc'):
                r=read(ep.parent/('physics_parked_smoke.json' if parked else 'physics_smoke.json'))
                assert r['stage_sha256']==sha(p) and r['passed'] and len(r['objects'])==3 and r['steps']==240
            for o,layout in zip(d['objects'],spec['scenes'][sid]['objects']):
                assert all(o[k]==v for k,v in layout.items())
                prim=l.GetPrimAtPath('/World/Objects/'+o['instance_id'])
                ref,=prim.referenceList.prependedItems
                file=(p.parent/ref.assetPath).resolve()
                assert o['asset_id']=='basket_woven' and file.name=='basket_woven.usdc'
                assert sha(file)==spec['assets'][file.parent.name+'/'+file.name]
                assert np.allclose(prim.attributes['xformOp:translate:benchmark'].default,o['parking_position_m' if parked else 'position_m'])
                assert prim.attributes['xformOp:rotateZ:benchmark'].default==o['yaw_deg']
    assert changes==['S06-T04']
    assert counts==Counter({0:20,1:68,2:10,3:2})
    print('Verified 10 scenes, 40 overlays, 20 settling reports, 100 frozen tasks. Minimum moves:',dict(counts))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('runtime',type=Path)
    cli.add_argument('v1_source',type=Path)
    args=cli.parse_args()
    verify(args.runtime,args.v1_source)
