"""Build a separate endpoint revision; never overwrite an existing runtime."""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for n in ('source','layouts','out','objects','evaluator'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();code=Path(__file__).parent
    assert not a.out.exists(), 'Choose a fresh output directory'
    assert a.out.resolve() not in (a.source.resolve(),a.layouts.resolve())
    assert a.source.resolve() not in a.out.resolve().parents and a.layouts.resolve() not in a.out.resolve().parents
    assert len(list(a.layouts.glob('S*/episodes.json')))==10
    shutil.copytree(a.source,a.out,ignore=shutil.ignore_patterns('*.log','manifest.json','protocol.json','runtime_files_sha256.json'))
    rows=[]
    for p in sorted(a.layouts.glob('S*/endpoint_changes.json')):rows.extend(json.loads(p.read_text()))
    (a.out/'endpoint_changes.json').write_text(json.dumps(rows,indent=2))
    (a.out/'endpoint_source.json').write_text(json.dumps({'runtime':str(a.source),'source_manifest':json.loads((a.source/'manifest.json').read_text())},indent=2))
    def run(script,*args):subprocess.run([sys.executable,str(code/script),*map(str,args)],check=True)
    run('build_adjusted_runtime.py','--source',a.source,'--layouts',a.layouts,'--out',a.out,'--objects',a.objects)
    for ep in a.out.glob('S*/episodes.json'):
        d=json.loads(ep.read_text());prior=json.loads((a.source/ep.parent.name/'episodes.json').read_text())
        assert d['objects']==prior['objects']
        for name in ('scene.usda','cleared_scene.usda','physics_only.usdc','physics_parked.usdc'):
            assert sha(ep.parent/name)==sha(a.source/ep.parent.name/name)
        d['revision']='multiobject-environment-s120-endpoints-v2-20261216'
        d['scaling']['layout_adjustment']='Object layout unchanged from adjusted s120 source. Unsafe robot endpoints relocated and shortest reference routes recomputed.'
        ep.write_text(json.dumps(d,indent=2,ensure_ascii=False))
    run('build_viewer.py','--out',a.out)
    run('render_adjusted_overview.py','--out',a.out,'--objects',a.objects)
    (a.out/'README.md').write_text('# Genie2 endpoint revision\n\nOnly task endpoints and shortest reference paths changed. Original multi-object definitions and all USD scenes are byte-identical to the source.\n\nGeometric and passive-object checks are in protocol.json. Endpoint physics must be validated separately with run_genie2_endpoint_suite.py; physical_validation_pending in episodes records generation-time status. Full navigation/manipulation is not certified.\n',encoding='utf-8')
    run('freeze_adjusted_revision.py','--out',a.out,'--evaluator',a.evaluator)

if __name__=='__main__':main()
