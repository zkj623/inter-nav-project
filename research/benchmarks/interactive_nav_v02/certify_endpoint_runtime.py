"""Package tested endpoints, refresh review files, and bind physical evidence."""
import argparse, hashlib, json, re, shutil, subprocess, sys
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for n in ('candidate','original','out','objects','evaluator','assembled-evidence'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();code=Path(__file__).parent
    assert not a.out.exists()
    assert a.candidate.resolve() not in a.out.resolve().parents and a.original.resolve() not in a.out.resolve().parents
    frozen=json.loads((a.candidate/'runtime_files_sha256.json').read_text())
    assert all(sha(a.candidate/n)==h for n,h in frozen.items())
    for grid in a.candidate.glob('S*/evaluation_grid.npz'):
        assert sha(grid)==sha(a.original/grid.parent.name/grid.name),'Official evaluation grid changed'
    assembly=json.loads((a.assembled_evidence/'evidence_assembly.json').read_text())
    assert assembly['runtime']==str(a.candidate)
    rows=[]
    for f in sorted((a.assembled_evidence/'checks').glob('S*/S*-T??-*.json')):
        d=json.loads(f.read_text());assert d['passed'],f
        assert d['source_episode_sha256']==sha(a.candidate/d['task'].split('-')[0]/'episodes.json')
        rows.append({'task':d['task'],'mode':d['mode'],'sha256':sha(f),'source_record':str(f),'passed':True})
    assert len(rows)==300 and len({(r['task'],r['mode']) for r in rows})==300
    shutil.copytree(a.candidate,a.out,ignore=shutil.ignore_patterns('*.log','manifest.json','protocol.json','runtime_files_sha256.json','validation_history'))
    def run(script,*args):subprocess.run([sys.executable,str(code/script),*map(str,args)],check=True)
    run('build_viewer.py','--out',a.out)
    run('refresh_endpoint_viewer.py','--out',a.out)
    run('render_adjusted_overview.py','--out',a.out,'--objects',a.objects)
    run('report_endpoint_repair.py','--source',a.original,'--runtime',a.out,'--out',a.out/'endpoint_review')
    changes=json.loads((a.out/'endpoint_review/cumulative_endpoint_changes.json').read_text())
    (a.out/'endpoint_changes.json').write_text(json.dumps(changes,indent=2))
    certificate={'complete':True,'passed':True,'tasks':100,'checks':300,'passed_checks':300,'changed_tasks':len(changes),'changed_endpoints':sum(len(t['changes']) for t in changes),'candidate_runtime':str(a.candidate),'original_runtime':str(a.original),'assembly_sha256':sha(a.assembled_evidence/'evidence_assembly.json'),'records':rows,'full_navigation_manipulation_validated':False,'scope':'Exact standby initialization, 90 degree turn, goal standby, and local 0.75m approach stopping within 0.1m; not full navigation/manipulation or repeated randomized reliability.'}
    (a.out/'endpoint_physics_validation.json').write_text(json.dumps(certificate,indent=2))
    (a.out/'README.md').write_text('# Genie2 起终点修订版\n\n'+f"本版调整 {len(changes)} 个任务、{certificate['changed_endpoints']} 个起终点。原冻结版本保持不变。机器人和多种交互物体保留真实尺寸，静态环境仍为 1.20×。\n\n"+'100 个任务的起点静置/转向、终点静置和局部驶入停车，共 300 项检查通过。证据索引见 endpoint_physics_validation.json；坐标、参考路径及对照地图见 endpoint_review/。这不等于完整导航搬运任务成功率。\n\n'+'episodes.json 中的 physical_validation_pending 表示生成候选数据时尚未复测；为保留原始试验输入哈希，该历史字段保持不变。最终状态以 protocol.json 和 endpoint_physics_validation.json 为准。robot_rollout_validated=False 仍表示完整导航与搬运未验证。\n\n'+'查看 index.html；任务和场景仍依赖服务器已有 GRScenes 与机器人资产，复制本目录到其他机器时需要保持引用资产可用。\n',encoding='utf-8')
    run('freeze_adjusted_revision.py','--out',a.out,'--evaluator',a.evaluator)
    page=a.out/'index.html';html=page.read_text()
    html=re.sub(r'<!-- SCALE_STATUS_BEGIN -->.*?<!-- SCALE_STATUS_END -->','<!-- SCALE_STATUS_BEGIN --><div style="padding:14px;background:#e4f4e7;color:#174c24;font-weight:bold">Geometry, passive object settling and 300 endpoint physics checks passed. Full navigation/manipulation remains unvalidated.</div><!-- SCALE_STATUS_END -->',html,flags=re.S)
    html=html.replace('当前是几何验证版本，尚未完成 G2 全身碰撞与交互闭环验证。','起终点局部物理检查已通过，完整导航与搬运闭环仍待验证。')
    html=html.replace('v0.2 · 地面修正与路径加长','1.20× 多物体 · 起终点位置修订')
    page.write_text(html)
    hashes={str(p.relative_to(a.out)):sha(p) for p in sorted(a.out.rglob('*')) if p.is_file() and p.suffix!='.log' and p.name not in ('protocol.json','runtime_files_sha256.json')}
    (a.out/'runtime_files_sha256.json').write_text(json.dumps(hashes,indent=2))
    p=json.loads((a.out/'protocol.json').read_text())
    p.update(name='GRScenes multiobject 1.20x with physically validated robot endpoints',release_ready_scope='Geometric, passive-object, and local robot endpoint checks; full navigation/manipulation unvalidated',status='geometry_passive_and_endpoint_physics_passed',robot_start_stability_validated=True,robot_endpoint_local_arrival_validated=True,robot_navigation_manipulation_validated=False,endpoint_physics_validation_sha256=sha(a.out/'endpoint_physics_validation.json'),runtime_hash_list_sha256=sha(a.out/'runtime_files_sha256.json'),endpoint_physical_gpus=[0,1,2,3])
    (a.out/'protocol.json').write_text(json.dumps(p,indent=2))
    for ep in a.out.glob('S*/episodes.json'):
        for name in ('episodes.json','evaluation_grid.npz','scene.usda','cleared_scene.usda','physics_only.usdc','physics_parked.usdc'):
            assert sha(ep.parent/name)==sha(a.candidate/ep.parent.name/name)
    print(json.dumps({k:v for k,v in certificate.items() if k!='records'}))

if __name__=='__main__':main()
