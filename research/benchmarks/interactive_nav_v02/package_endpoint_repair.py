"""Package the certified runtime, raw endpoint evidence, and revision history."""
import argparse, hashlib, json, shutil, subprocess, zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for n in ('runtime','evidence','baseline','out','archive'):ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--run',type=Path,action='append',default=[]);ap.add_argument('--supplemental',type=Path,action='append',default=[]);a=ap.parse_args();code=Path(__file__).parent
    result=json.loads((a.evidence/'endpoint_repair_result.json').read_text());assert result['all_passed'] and result['records']==300
    assert not a.out.exists() and not a.archive.exists();a.out.mkdir(parents=True)
    for name in ['checks','relocations']:shutil.copytree(a.evidence/name,a.out/name)
    for name in ['ENDPOINT_REPAIR_REPORT.md','endpoint_repair_result.json','all_checks.csv','failed_checks.csv','summary.json','validation-protocol.json','evidence_assembly.json']:
        shutil.copy2(a.evidence/name,a.out/name)
    shutil.copytree(a.runtime,a.out/'benchmark_runtime')
    source=a.out/'source';source.mkdir()
    names=['repair_robot_endpoints.py','extract_low_surface_edges.py','materialize_endpoint_repair.py','assemble_endpoint_evidence.py','certify_endpoint_runtime.py','finalize_endpoint_repair.py','report_endpoint_repair.py','package_endpoint_repair.py','refresh_endpoint_viewer.py','GENIE2_ENDPOINT_REPAIR.md']
    for name in names:shutil.copy2(code/name,source/name)
    for name in ['check_genie2_endpoints.py','run_genie2_endpoint_suite.py','summarize_genie2_endpoints.py']:
        shutil.copy2(code/'g2_navigation'/name,source/name)
    (source/'SHA256.json').write_text(json.dumps({f.name:sha(f) for f in source.iterdir()},indent=2))
    history=a.out/'history';history.mkdir();failures=[]
    assembly=json.loads((a.evidence/'evidence_assembly.json').read_text())
    source_runtime={s['source_evidence']:Path(s['source_runtime']) for s in assembly['scenes']}
    for run in a.run:
        for f in sorted((run/'checks').glob('S*/S*-T??-*.json')):
            d=json.loads(f.read_text())
            if d['passed']:continue
            dest=history/run.name/f.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(f,dest)
            runtime=source_runtime.get(str(run))
            if runtime is None and (run/'run-inputs.json').exists():runtime=Path(json.loads((run/'run-inputs.json').read_text())['runtime'])
            if runtime is not None:
                sid=d['task'].split('-')[0];ep=runtime/sid/'episodes.json';assert sha(ep)==d['source_episode_sha256']
                inputs=history/run.name/'inputs'/sid;inputs.mkdir(parents=True,exist_ok=True);shutil.copy2(ep,inputs/'episodes.json')
                assert sha(runtime/sid/'evaluation_grid.npz')==sha(a.runtime/sid/'evaluation_grid.npz')
                for n in ['manifest.json','protocol.json']:shutil.copy2(runtime/n,history/run.name/n)
            failures.append({'run':str(run),'source_file':str(f),'sha256':sha(f),'task':d['task'],'mode':d['mode'],'reason':d['reason'],'input_episode_sha256':d['source_episode_sha256'],'packaged_file':str(dest.relative_to(a.out))})
    (history/'failed_iterations.json').write_text(json.dumps(failures,indent=2))
    for name in ['summary.json','failed_checks.csv']:
        if (a.baseline/name).exists():shutil.copy2(a.baseline/name,history/('baseline_'+name))
    supplementary=[]
    for run in a.supplemental:
        files=sorted((run/'checks').glob('S*/S*-T??-*.json'));assert files
        for f in files:
            d=json.loads(f.read_text());assert d['passed'] and d.get('hard_reset')
            assert d['source_episode_sha256']==sha(a.runtime/d['task'].split('-')[0]/'episodes.json')
            supplementary.append({'file':str(f),'sha256':sha(f),'task':d['task'],'mode':d['mode'],'passed':True})
        shutil.copytree(run/'checks',a.out/'supplementary_checks'/run.name)
    (a.out/'supplementary_checks.json').write_text(json.dumps(supplementary,indent=2))
    with zipfile.ZipFile(a.out/'run_logs.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for run in a.run:
            for f in sorted(run.rglob('*.log')):z.write(f,str(Path(run.name)/f.relative_to(run)))
            outer=run.with_suffix('.log')
            if outer.exists():z.write(outer,run.name+'/suite.log')
    commit=subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD'],text=True).strip()
    supplementary_note=f'另有 {len(supplementary)} 条独立完整重置复核记录，见 supplementary_checks/，不计入上述 300 项。' if supplementary else ''
    readme=f'''# Genie2 起终点修订材料

调整 {result['changed_tasks']} 个任务、{result['changed_endpoints']} 个起终点。最终 100 个任务的 300 项局部物理检查全部通过，原版本保持不变，场景和多物体定义保持不变。

- [复测报告](ENDPOINT_REPAIR_REPORT.md)
- [坐标调整及地图](relocations/ENDPOINT_CHANGES.md)
- [坐标明细 CSV](relocations/endpoint_changes.csv)
- [逐项实测 CSV](all_checks.csv)
- [最终 benchmark](benchmark_runtime/README.md)

服务器正式目录：`{a.runtime}`。

服务器代码提交：`{commit}`。代码位于独立工作树 `inter-nav-benchmark-s120-20261210` 的 `feature/grscenes-multiobject-s120` 分支；本次没有推送 GitHub。

`checks/` 保存 300 条最终原始记录及诊断地图；`evidence_assembly.json` 记录各完整场景的实际运行来源和逐字节一致性证明。修订中未通过的 {len(failures)} 条记录保存在 `history/`，不计入最终通过数。{supplementary_note}运行日志保存在 `run_logs.zip`。`FILES_SHA256.json` 可校验整个材料包。

本次验证起点初始化与转向、终点静置和局部驶入停车，不是完整导航搬运成功率。最终数据仍依赖服务器已有 GRScenes 和 Genie2 资产，材料包不包含所有外部模型。使用的 GPU 为 0、1、2、3，未使用 5、6、7。
'''
    (a.out/'README.md').write_text(readme,encoding='utf-8')
    hashes={str(p.relative_to(a.out)).replace('\\','/'):sha(p) for p in sorted(a.out.rglob('*')) if p.is_file()}
    (a.out/'FILES_SHA256.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False))
    with zipfile.ZipFile(a.archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(a.out.rglob('*')):
            if f.is_file():z.write(f,str(f.relative_to(a.out)))
    print(json.dumps({'files':len(hashes)+1,'archive':str(a.archive),'bytes':a.archive.stat().st_size,'archive_sha256':sha(a.archive),'git_commit':commit}))

if __name__=='__main__':main()
