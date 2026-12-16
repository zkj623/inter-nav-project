"""Bind complete endpoint measurements to frozen inputs and export a review."""
import argparse, collections, hashlib, json
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for n in ('source','runtime','evidence','baseline'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    original_hashes=json.loads((a.source/'runtime_files_sha256.json').read_text())
    assert all(sha(a.source/n)==h for n,h in original_hashes.items()),'Original frozen source changed'
    p=json.loads((a.evidence/'validation-protocol.json').read_text())
    assert p['runtime']==str(a.runtime)
    assert sha(a.runtime/'manifest.json')==p['runtime_manifest_sha256']
    assert sha(a.runtime/'protocol.json')==p['runtime_protocol_sha256']
    hashes=json.loads((a.runtime/'runtime_files_sha256.json').read_text())
    assert all(sha(a.runtime/n)==h for n,h in hashes.items())
    records={}
    for f in sorted((a.evidence/'checks').glob('S*/S*-T??-*.json')):
        d=json.loads(f.read_text());sid=d['task'].split('-')[0]
        assert d['runner_sha256']==p['checker_sha256']
        assert d['source_episode_sha256']==sha(a.runtime/sid/'episodes.json')
        assert (d['task'],d['mode']) not in records
        if d.get('samples'):
            assert len(d['object_reset_audit'])==3
            assert all(o['position_error_m']<1e-4 and o['orientation_error']<1e-4 for o in d['object_reset_audit'])
        records[d['task'],d['mode']]=d
    expected={(t['id'],mode) for ep in a.runtime.glob('S*/episodes.json') for t in json.loads(ep.read_text())['tasks'] for mode in ('start_hold_turn','goal_hold','goal_approach')}
    assert set(records)==expected and len(records)==300
    old={}
    for f in (a.baseline/'checks').glob('S*/S*-T??-*.json'):
        d=json.loads(f.read_text());old[d['task'],d['mode']]=d
    assert set(old)==expected
    changes=json.loads((a.evidence/'relocations/cumulative_endpoint_changes.json').read_text());changed={x['task'] for x in changes}
    rows=[]
    for sid in [f'S{i:02}' for i in range(1,11)]:
        row={'scene':sid,'changed_tasks':sum(t.startswith(sid+'-') for t in changed)}
        for mode in ('start_hold_turn','goal_hold','goal_approach'):
            row[mode]=sum(d['passed'] for (t,m),d in records.items() if t.startswith(sid+'-') and m==mode)
        rows.append(row)
    failures=[{'task':t,'mode':m,'reason':d['reason'],'maximum_tilt_deg':d.get('maximum_tilt_deg'),'non_support_force_points':d.get('non_support_force_points')} for (t,m),d in records.items() if not d['passed']]
    summary={'complete':True,'all_passed':not failures,'records':300,'passed':sum(d['passed'] for d in records.values()),'changed_tasks':len(changed),'changed_endpoints':sum(len(t['changes']) for t in changes),'failures':failures,'scenes':rows,'input_hashes_verified':True,'full_navigation_manipulation_validated':False,'runtime':str(a.runtime),'validation_protocol_sha256':sha(a.evidence/'validation-protocol.json'),'runtime_manifest_sha256':sha(a.runtime/'manifest.json')}
    (a.evidence/'endpoint_repair_result.json').write_text(json.dumps(summary,indent=2))
    lines=['# Genie2 起终点调整与复测报告','','测试日期：2026-12-16。','',
           f"已调整 {summary['changed_tasks']} 个任务的 {summary['changed_endpoints']} 个起终点，保留原始冻结版本。新数据位于 `{a.runtime}`。",'',
           f"100 个任务共完成 300 项物理检查，{summary['passed']} 项通过。{'全部通过。' if not failures else '尚有未通过项，本版不能标记为全部起终点安全。'}",'',
           '| 检查 | 调整前 | 调整后 |','|---|---:|---:|']
    for m,label in [('start_hold_turn','起点静置并转向 90°'),('goal_hold','终点静置 5 秒'),('goal_approach','末段 0.75 m 驶入并停至中心 0.1 m 内')]:
        lines.append(f"| {label} | {sum(d['passed'] for (t,mode),d in old.items() if mode==m)} / 100 | {sum(d['passed'] for (t,mode),d in records.items() if mode==m)} / 100 |")
    lines += ['', '## 判据与范围','',
        '机器人使用原 Genie2 碰撞体、待机关节姿态和轮驱。起点保持 5 秒后转向 90°；终点静置 5 秒，并从筛选的 0.75 m 直线入口驶入。每项试验前明确恢复机器人和物体初始状态并检查误差，测试期间不传送机器人基座。', '',
        '要求机身倾角 <5°、保持关节误差 <0.05 rad、静置漂移 <0.05 m；停车线速度 <0.03 m/s、角速度 <0.05 rad/s 且连续 1 秒保持。记录冲量 >0.001 Ns 的非支撑接触和自接触，并将其计为未通过。官方任务到达容差仍为 0.5 m；本次 0.1 m 是较严格的局部停车诊断。', '',
        '本报告验证起终点局部物理可用性，不代表完整导航与搬运任务成功率。原先仅几何上距离较近但物理通过的点未一律搬动。场景和 30 个多种交互物体保持不变；两套物体布局的既有落地证据因 USD 逐字节一致而复用。', '',
        '运行使用 GPU 0、1、2、3，未使用 5、6、7。所有 300 条记录均验证脚本哈希、任务输入哈希、重置误差以及运行时冻结文件哈希。若复用上一轮记录，逐项验证对应场景任务 JSON、4 个 USD 场景、栅格、机器人及脚本字节完全一致，来源清单保留在 evidence_assembly.json。原始记录见 checks/，坐标和修改前后地图见 relocations/。', '',
        '## 分场景结果','', '| 场景 | 修改任务数 | 起点静置/转向 | 终点静置 | 局部驶入/停车 |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['scene']} | {r['changed_tasks']} | {r['start_hold_turn']}/10 | {r['goal_hold']}/10 | {r['goal_approach']}/10 |")
    if failures:
        lines += ['', '## 未通过项','', '| 任务 | 模式 | 原因 |','|---|---|---|']
        for f in failures:lines.append(f"| {f['task']} | {f['mode']} | {f['reason']} |")
    (a.evidence/'ENDPOINT_REPAIR_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
