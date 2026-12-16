"""Summarize physical endpoint trials without turning them into navigation scores."""
import argparse,collections,csv,hashlib,json,math
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def classify(d):
    reasons=[]
    if not d.get('samples'):
        return [d.get('reason','no_physical_measurements')]
    if d.get('reset_position_error_m',math.inf)>=1e-4 or d.get('reset_joint_error_rad',math.inf)>=1e-4:reasons.append('initialization_mismatch')
    if (d.get('abort_state') or {}).get('nonfinite_state'):reasons.append('nonfinite_physics_state')
    abort_position=(d.get('abort_state') or {}).get('position') or []
    if len(abort_position)==3 and all(v is not None for v in abort_position) and math.dist(abort_position,d['requested_position_m'])>2:reasons.append('large_pose_jump_after_contact')
    if d['maximum_tilt_deg']>=5:reasons.append('tilt_over_5deg')
    if d['maximum_held_joint_error_rad']>=.05:reasons.append('joint_hold_error')
    if d['non_support_force_points']:reasons.append('non_support_contact')
    if d['self_force_points']:reasons.append('self_contact')
    if d['reason'] in ('timeout','unstable'):reasons.append(d['reason'])
    if d['mode']=='start_hold_turn' and not (d.get('initial_hold') or {}).get('passed'):reasons.append('initial_hold_failed')
    if d['mode']=='goal_hold' and max(s['drift_m'] for s in d['samples'])>=.05:reasons.append('goal_hold_drift_over_5cm')
    return reasons

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--partial',action='store_true');a=ap.parse_args();root=a.out
    protocol=json.loads((root/'validation-protocol.json').read_text());runtime=Path(protocol['runtime'])
    records=[];rows=[];taskmap=collections.defaultdict(dict)
    for p in sorted((root/'checks').glob('S*/S*-T??-*.json')):
        d=json.loads(p.read_text());assert d['runner_sha256']==protocol['checker_sha256'],p
        sid=d['task'].split('-')[0];assert d['source_episode_sha256']==sha(runtime/sid/'episodes.json'),p
        if d.get('samples'):
            assert len(d['object_reset_audit'])==len(json.loads((runtime/sid/'episodes.json').read_text())['objects']),p
            assert all(o['position_error_m']<1e-4 and o['orientation_error']<1e-4 for o in d['object_reset_audit']),p
        records.append(d);taskmap[d['task']][d['mode']]=d
        actors=collections.Counter(c['actor1'] if c['actor0'].startswith('/robot') else c['actor0'] for c in d.get('contacts',[]) if not c['self'])
        initial=d.get('initial_hold');samples=d.get('samples',[]);final=d.get('final',{})
        abort=d.get('abort_state') or {};abort_position=abort.get('position',[])
        abort_drift=math.dist(abort_position[:2],d['requested_position_m'][:2]) if len(abort_position)>=2 and all(v is not None for v in abort_position[:2]) else None
        all_drifts=[s['drift_m'] for s in samples]+([] if abort_drift is None else [abort_drift])
        hold_drifts=[s['drift_m'] for s in samples if s['t']<5]+([abort_drift] if abort_drift is not None and abort.get('t',6)<5 else [])
        episode=json.loads((runtime/sid/'episodes.json').read_text());task=next(t for t in episode['tasks'] if t['id']==d['task']);tolerance=task['goal_tolerance_m']
        streak=0;region_stop=False
        for sample in samples:
            quiet=sample['goal_distance_m']<=tolerance and sample['speed_m_s']<.03 and sample['angular_rad_s']<.05
            streak=streak+1 if quiet else 0
            region_stop|=streak>=11
        row={'task':d['task'],'mode':d['mode'],'passed':d['passed'],'initial_hold_passed':None if d['mode']!='start_hold_turn' else bool(initial and initial['passed']),
             'reason':d['reason'],'diagnoses':classify(d),'state':d['state'],'physical_measurements':bool(samples),
             'maximum_tilt_deg':d.get('maximum_tilt_deg'),'maximum_drift_m':max(all_drifts,default=None),
             'initial_hold_maximum_drift_m':max(hold_drifts,default=None),
             'final_speed_m_s':final.get('speed_m_s'),'final_angular_rad_s':final.get('angular_rad_s'),'final_goal_error_m':final.get('goal_distance_m'),
             'non_support_force_points':d.get('non_support_force_points',0),'self_force_points':d.get('self_force_points',0),
             'initial_high_band_projection_gap_m':d.get('endpoint_projection_gap_m'),'initial_low_augmented_projection_gap_m':d.get('endpoint_low_obstacle_projection_gap_m'),
             'minimum_high_band_projection_gap_m':d.get('minimum_sampled_projection_gap_m'),
             'minimum_low_augmented_projection_gap_m':d.get('minimum_low_obstacle_projection_gap_m'),
             'full_rotation_high_band_gap_m':d.get('full_rotation_projection_gap_m'),
             'near_obstacle_under_5cm':d.get('near_obstacle_under_5cm'),
             'benchmark_goal_tolerance_m':tolerance,'benchmark_region_stop_observed':region_stop if d['mode']=='goal_approach' else None,
             'abort_state':abort,'contact_actors':dict(actors),'requested_position_m':d.get('requested_position_m'),'result_file':str(p.relative_to(root))}
        rows.append(row)
    modes={m:{'completed':sum(d['mode']==m for d in rows),'passed':sum(d['mode']==m and d['passed'] for d in rows),'physical_trials':sum(d['mode']==m and d['physical_measurements'] for d in rows)} for m in ('start_hold_turn','goal_hold','goal_approach')}
    failed=[r for r in rows if not r['passed']]
    summary={'complete':len(rows)==300 and len(taskmap)==100,'checks_completed':len(rows),'checks_passed':sum(d['passed'] for d in rows),
             'modes':modes,'initial_holds_completed':sum(r['mode']=='start_hold_turn' for r in rows),'initial_holds_passed':sum(r['initial_hold_passed'] is True for r in rows),
             'tasks_all_three_passed':sum(len(v)==3 and all(d['passed'] for d in v.values()) for v in taskmap.values()),
             'maximum_tilt_deg':max((r['maximum_tilt_deg'] for r in rows if r['maximum_tilt_deg'] is not None),default=None),
             'instability_aborts':sum(r['reason']=='unstable' for r in rows),'failed_checks':len(failed),'failed_tasks':sorted({r['task'] for r in failed}),
             'near_high_band_obstacle_checks':sum(r['near_obstacle_under_5cm'] is True for r in rows),
             'goal_approach_benchmark_region_stops':sum(r['benchmark_region_stop_observed'] is True for r in rows),
             'failed_check_examples':[{'task':r['task'],'mode':r['mode'],'diagnoses':r['diagnoses']} for r in failed[:12]]}
    if a.partial:print(json.dumps(summary,ensure_ascii=False));return
    assert summary['complete'],'Suite incomplete; use --partial to inspect progress'
    frozen=json.loads((runtime/'runtime_files_sha256.json').read_text());assert all(sha(runtime/n)==h for n,h in frozen.items()),'Frozen runtime changed'
    summary.update(scope=protocol['scope'],frozen_runtime_unchanged=True,rows=rows,protocol=protocol)
    (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    fields=['task','mode','passed','initial_hold_passed','reason','diagnoses','maximum_tilt_deg','initial_hold_maximum_drift_m','final_goal_error_m','final_speed_m_s','benchmark_goal_tolerance_m','benchmark_region_stop_observed','non_support_force_points','self_force_points','minimum_high_band_projection_gap_m','minimum_low_augmented_projection_gap_m','initial_high_band_projection_gap_m','initial_low_augmented_projection_gap_m','requested_position_m','contact_actors','abort_state','result_file']
    for name,selected in [('all_checks.csv',rows),('failed_checks.csv',failed)]:
        with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fields,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(selected)
    lines=['# Genie2 起终点物理实测报告','','测试日期：2026-12-16。',f'冻结 benchmark：`{runtime}`。','',
           '## 结果','',f"100 个任务共完成 {len(rows)} 项检查，其中 {sum(r['physical_measurements'] for r in rows)} 项包含实际物理测量。",'','| 检查 | 通过 / 完成 |','|---|---:|',
           f"| 起点前 5 秒静置初始化 | {summary['initial_holds_passed']} / 100 |",
           f"| 起点静置并实转 90°、停住 | {modes['start_hold_turn']['passed']} / 100 |",
           f"| 目标点静置 5 秒 | {modes['goal_hold']['passed']} / 100 |",
           f"| 从终点前 0.75 m 驶入并安全刹停至中心 0.1 m 内 | {modes['goal_approach']['passed']} / 100 |",
           f"| 末段试验中观测到官方目标区域内停稳 | {summary['goal_approach_benchmark_region_stops']} / 100 |",'',
           f"全部三类检查同时通过的任务：{summary['tasks_all_three_passed']} / 100。物理实测最大倾角 {summary['maximum_tilt_deg']:.3f}°；因超过 20° 或异常位姿而中止的检查：{summary['instability_aborts']} 项。",'',
           '## 方法和判据','',
           '- 使用原始 32 个独立关节的 RSI 待机姿态、原始机器人碰撞体、质量及关节力矩限制。每项测试开始前重置机器人和三个交互物体，测试中通过轮关节驱动运动，不改变基座位姿。',
           '- 物理步频 120 Hz，测量 10 Hz。末段平移指令上限 0.15 m/s，起点转向上限 0.3 rad/s；停车空间结论仅覆盖该速度下的局部驶入。静置要求机身倾角 <5°、保持关节误差 <0.05 rad、平面漂移 <0.05 m；末段停车要求目标误差 ≤0.1 m、线速度 <0.03 m/s、角速度 <0.05 rad/s，连续 1 秒保持。',
           '- 真实 PhysX 接触用于检查自碰和非地面支撑接触，冲量阈值为 0.001 Ns。竖直法向绝对值 >0.7 且接触高度 <0.08 m 的点作为支撑；接触地毯边缘等斜面/侧面的事件单独保留。',
           '- 起点测试使用初始物体布局。交互任务的终点测试使用冻结的全部物体停放布局，对照任务使用初始布局；未实测从起点完成搬运后到达终点的完整任务。',
           '- 末段入口为经过几何筛查的 0.75 m 直线，优先采用参考路径的末端方向，必要时搜索其他入场方向。这是终点空间及轮驱停车测试，不计作导航算法成功率。无可用直线入口时保留“尚未验证曲线进入”的结果。',
           '- 倾角保护中止不等于已完整观测到侧翻落地；伴随大幅位姿跳变或非有限状态的案例归为仿真失稳/求解异常，原始中止状态保留在 JSON。',
           '- 近中心停车的 0.1 m 是附加诊断要求，官方到达仍按各任务的 `goal_tolerance_m`（本版 0.5 m）。报告另列目标区域内连续 1 秒停稳的观测；近中心诊断未通过不直接等同于官方到达失败。接触和姿态异常继续单独保留。',
           '- 距离采用真实待机碰撞外形在 0.03 m 栅格上的投影估计。补充 1.5–12 cm 高度的低矮结构作为诊断。低矮地毯/地台可能位于轮子下方，投影重叠须结合实际接触和稳定性判断，不能直接当作三维碰撞距离。',
           '- 主测试物理 GPU 为 0、2、3，补测为 0、2，未使用 5、6、7。原冻结 runtime 的全部哈希仍一致。',
           '- 每项试验在 World.reset 后显式恢复所有交互物体的位置和朝向，并断言误差 <0.1 mm / 四元数误差 <1e-4；出现异常位姿后执行完整物理重置。初次物理初始化在远离场景的暂存位置完成，测量从任务指定起点开始。',
           '- 较早批次因 Isaac Sim 4.2 在重置时覆盖物体默认位置而作废，其统计未纳入本报告；本报告仅使用 verified 目录下重新执行的结果。','',
           '## 未通过项目','', '| 任务 | 检查 | 最大倾角（°） | 非支撑接触点 | 主要原因 |','|---|---|---:|---:|---|']
    labels={'start_hold_turn':'起点静置/转向','goal_hold':'终点静置','goal_approach':'末段驶入/停车'}
    for row in failed:
        tilt='—' if row['maximum_tilt_deg'] is None else f"{row['maximum_tilt_deg']:.3f}"
        lines.append(f"| {row['task']} | {labels[row['mode']]} | {tilt} | {row['non_support_force_points']} | {', '.join(row['diagnoses'])} |")
    lines += ['', '具体接触对象、坐标、时序、最大漂移及原始报告路径见 `failed_checks.csv` 和 `summary.json`。原始物理证据位于 `checks/Sxx/`。','',
              '## 后续处理','', '应优先修正实际发生接触、倾斜或漂移的起终点，并在独立的新数据版本中复测。几何投影间距不足 5 cm 但物理通过的点单独标记为较近，不与实际碰撞混为同一结论。完整导航、物体搬运和多次随机复现实验仍属于后续验证范围。','']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','protocol')},ensure_ascii=False))

if __name__=='__main__':main()
