"""Combine whole-scene trials only when their exact physical inputs match.

Never relabel a failed record or mix modes from different runs of one scene.
"""
import argparse, hashlib, json, shutil
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--source',nargs=2,action='append',metavar=('RUNTIME','EVIDENCE'),required=True)
    ap.add_argument('--protocol-template',type=Path,required=True)
    a=ap.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
    protocol=json.loads(a.protocol_template.read_text());sources=[]
    for ep in sorted(a.runtime.glob('S*/episodes.json')):
        sid=ep.parent.name;selected=None
        for rt,ev in reversed(a.source):
            rt,ev=Path(rt),Path(ev);folder=ev/'checks'/sid
            if not (rt/sid/'episodes.json').exists():continue
            inputs=['episodes.json','evaluation_grid.npz','scene.usda','cleared_scene.usda','physics_only.usdc','physics_parked.usdc']
            if not all(sha(rt/sid/n)==sha(a.runtime/sid/n) for n in inputs):continue
            for f in (a.runtime/'physics_assets').rglob('*'):
                if f.is_file():assert sha(f)==sha(rt/'physics_assets'/f.relative_to(a.runtime/'physics_assets'))
            files=sorted(folder.glob(sid+'-T??-*.json'))
            if len(files)!=30:continue
            for f in files:
                d=json.loads(f.read_text());assert d['source_episode_sha256']==sha(ep)
                assert d['runner_sha256']==protocol['checker_sha256']
            selected={'scene':sid,'source_runtime':str(rt),'source_evidence':str(ev),'source_manifest_sha256':sha(rt/'manifest.json'),'source_protocol_sha256':sha(rt/'protocol.json'),'input_hashes':{n:sha(ep.parent/n) for n in inputs},'records':{str(f.relative_to(ev)):sha(f) for f in files}}
            shutil.copytree(folder,a.out/'checks'/sid)
            break
        assert selected is not None,'No complete matching scene evidence: '+sid
        sources.append(selected)
    protocol.update(runtime=str(a.runtime),runtime_manifest_sha256=sha(a.runtime/'manifest.json'),runtime_protocol_sha256=sha(a.runtime/'protocol.json'),physical_gpus=[0,1,2,3],evidence_assembly=True,assembly_scope='Whole-scene records reused only after byte-identical episode, raster, all USD states and physics asset checks. Actual source runtimes and record hashes are in evidence_assembly.json; this file does not claim a new execution.')
    (a.out/'validation-protocol.json').write_text(json.dumps(protocol,indent=2))
    (a.out/'evidence_assembly.json').write_text(json.dumps({'runtime':str(a.runtime),'scenes':sources,'protocol_template':str(a.protocol_template),'protocol_template_sha256':sha(a.protocol_template)},indent=2))
    print('Assembled',len(sources),'whole scenes, 300 unmodified records')

if __name__=='__main__':main()
