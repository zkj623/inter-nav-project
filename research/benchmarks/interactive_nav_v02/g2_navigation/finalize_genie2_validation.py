"""Combine immutable primary checks and official goal-region follow-up evidence."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--wait', action='store_true')
a = ap.parse_args()
root = a.out
while a.wait and not (root / 'followups-complete.json').exists():
    time.sleep(5)
assert json.loads((root / 'followups-complete.json').read_text())['complete']
subprocess.run([sys.executable, str(Path(__file__).with_name('summarize_genie2_endpoints.py')), '--out', str(root)], check=True)
s = json.loads((root / 'summary.json').read_text())
p = json.loads((root / 'followup-protocol.json').read_text())
extra = [json.loads(f.read_text()) for f in sorted((root / 'goal-region').glob('S*/S*-T??-*.json'))]
assert {d['task'] for d in extra} == {t for tasks in p['goal_region_tasks'].values() for t in tasks}
assert all(d['runner_sha256'] == p['goal_region_checker_sha256'] for d in extra)
confirmed = [json.loads(f.read_text()) for f in sorted((root / 'confirmations').glob('S*/S*-T??-*.json'))]
assert {d['task'] for d in confirmed} == set(p['independent_hard_reset_confirmations'])
assert all(d['hard_reset'] and d['runner_sha256'] == p['primary_checker_sha256'] for d in confirmed)
runtime = Path(s['protocol']['runtime'])
for d in extra + confirmed:
    episode = runtime / d['task'].split('-')[0] / 'episodes.json'
    assert d['source_episode_sha256'] == hashlib.sha256(episode.read_bytes()).hexdigest()
    if d.get('samples'):
        assert len(d['object_reset_audit']) == len(json.loads(episode.read_text())['objects'])
        assert all(o['position_error_m'] < 1e-4 and o['orientation_error'] < 1e-4 for o in d['object_reset_audit'])
safe = {r['task'] for r in s['rows'] if r['mode'] == 'goal_approach' and r['passed']}
safe.update(d['task'] for d in extra if d['passed'])
stopped={r['task'] for r in s['rows'] if r['mode']=='goal_approach' and r['benchmark_region_stop_observed']}
tolerances={r['task']:r['benchmark_goal_tolerance_m'] for r in s['rows']}
for d in extra:
    streak=0
    for v in d.get('samples',[]):
        quiet=v['goal_distance_m']<=tolerances[d['task']] and v['speed_m_s']<.03 and v['angular_rad_s']<.05
        streak=streak+1 if quiet else 0
        if streak>=11:stopped.add(d['task'])
alltasks = {r['task'] for r in s['rows']}
s['official_goal_region_followups'] = [{k: d.get(k) for k in ['task', 'passed', 'reason', 'maximum_tilt_deg', 'non_support_force_points', 'self_force_points', 'final']} for d in extra]
s['goal_region_safe_arrival_demonstrated_tasks'] = sorted(safe)
s['goal_region_safe_arrival_not_demonstrated_tasks'] = sorted(alltasks - safe)
s['goal_region_stop_observed_tasks']=sorted(stopped)
s['goal_region_stop_not_observed_tasks']=sorted(alltasks-stopped)
s['independent_initialization_confirmations'] = [{k: d.get(k) for k in ['task', 'passed', 'reason', 'maximum_tilt_deg', 'initial_hold', 'non_support_force_points']} for d in confirmed]
s['near_start_projection_tasks'] = [r['task'] for r in s['rows'] if r['mode'] == 'start_hold_turn' and r['initial_high_band_projection_gap_m'] < .05]
stable_starts=[]
contact_only_starts=[]
for row in s['rows']:
    if row['mode']!='start_hold_turn':continue
    d=json.loads((root/row['result_file']).read_text())
    hold=[v for v in d['samples'] if v['t']<5]
    recent=[v for v in hold if v['t']>=4]
    stable=bool(d.get('initial_hold') is not None and recent and max(v['tilt_deg'] for v in hold)<5 and max(v['held_joint_error_rad'] for v in hold)<.05 and max(v['drift_m'] for v in hold)<.05 and all(v['speed_m_s']<.03 and v['angular_rad_s']<.05 for v in recent))
    if stable:stable_starts.append(d['task'])
    if stable and not row['initial_hold_passed']:contact_only_starts.append(d['task'])
s['initial_stability_excluding_contact_passed_tasks']=stable_starts
s['initial_contact_only_alert_tasks']=contact_only_starts
(root / 'summary.json').write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding='utf-8')
lines = ['', '## 官方到达范围补测', '',
         f'对中心停车未通过的 {len(extra)} 个任务，补测原定 0.5 m 到达范围内的停车。入口距目标 0.75 m，名义刹车距离为 0.45 m，仍要求连续 1 秒停稳，并通过相同的姿态和接触检查。', '',
         f'合并主测试和补测，**{len(stopped)}/100** 个任务观测到在官方范围内连续 1 秒停稳；其中 **{len(safe)}/100** 同时通过姿态、关节保持及无异常接触检查。前一数字允许途中或停车时存在接触报警。两者都是局部终点空间检查，不是完整导航任务成功率。', '',
         '尚未通过所测末段入口验证的任务：' + (', '.join(sorted(alltasks - safe)) or '无') + '。未验证的曲线入口仍可能可行；终点中心静置异常也不等同于整个 0.5 m 范围不可用。', '',
         '`goal_reached_and_stopped` 仅表示距离与速度满足停车条件；补测通过还要求姿态、关节保持及接触检查达标。接触报警须结合具体部位解释，不能一律称为失稳或不可达。', '',
         '| 任务 | 补测通过 | 最大倾角（°） | 非支撑 / 自碰接触点 | 结束原因 |', '|---|---|---:|---:|---|']
for d in extra:
    tilt = '—' if d.get('maximum_tilt_deg') is None else f"{d['maximum_tilt_deg']:.3f}"
    contact = f"{d.get('non_support_force_points', 0)} / {d.get('self_force_points', 0)}" if d.get('samples') else '—'
    lines.append(f"| {d['task']} | {'是' if d['passed'] else '否'} | {tilt} | {contact} | {d['reason']} |")
lines += ['', '## 独立完整重置复核', '', '以下试验重新启动仿真进程并完整重置物理世界，复核严重初始化异常是否仍然出现。', '']
for d in confirmed:
    held = d.get('initial_hold')
    status = '通过' if held and held['passed'] else '未完成（静置期间保护中止）' if held is None else '未通过综合判据'
    lines.append(f"- {d['task']}：初始化{status}；最大倾角 {d['maximum_tilt_deg']:.3f}°，非支撑接触点累计 {d['non_support_force_points']}，结束原因 `{d['reason']}`。")
lines += ['', '补测证据位于 `goal-region/Sxx/`，独立复核证据位于 `confirmations/Sxx/`。重复接触点数量是累计事件数量，不是独立障碍物个数。', '']
lines += ['## 起点净空与异常分级', '',
          f"单独看静置阶段的倾角、关节保持、漂移与最终速度，{len(stable_starts)}/100 个起点达标；加入无异常接触的综合判据后为 {s['initial_holds_passed']}/100。仅因接触判据未通过的起点：" + (', '.join(contact_only_starts) or '无') + '。这类点不能直接称为失稳，转向阶段结果仍需另外查看。', '',
          f"按原障碍高度带与真实待机碰撞外形的保守栅格投影，{len(s['near_start_projection_tasks'])}/100 个起点的初始间距估计小于 5 cm。此值是约 3 cm 分辨率下的投影余量，不是精确三维表面距离；不能据此直接判定实际碰撞。", '',
          '对应任务：' + ', '.join(s['near_start_projection_tasks']) + '。', '',
          '下表仅列静置初始化综合判据未通过的点。单次轻微接触、明显倾斜和求解发散须分别理解；详细事件与复核结果保留在原始数据中。', '',
          '| 任务 | 静置阶段最大倾角（°） | 静置漂移（m） | 静置非支撑接触点 |', '|---|---:|---:|---:|']
for row in s['rows']:
    if row['mode'] != 'start_hold_turn' or row['initial_hold_passed']:
        continue
    d = json.loads((root / row['result_file']).read_text())
    tilts = [v['tilt_deg'] for v in d['samples'] if v['t'] < 5]
    abort = d.get('abort_state') or {}
    if abort.get('t', 6) < 5 and abort.get('tilt_deg') is not None:
        tilts.append(abort['tilt_deg'])
    count = (d.get('initial_hold') or {}).get('non_support_force_points', d['non_support_force_points'])
    lines.append(f"| {d['task']} | {max(tilts, default=0):.3f} | {row['initial_hold_maximum_drift_m']:.5f} | {count} |")
lines += ['', '超过 20°或出现异常位姿时提前保护中止。伴随大幅位姿跳变的结果归为仿真失稳，不能视作真实机器人侧翻角度预测。', '']
with (root / 'REPORT.md').open('a', encoding='utf-8') as f:
    f.write('\n'.join(lines))
files = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob('*') if f.is_file() and f.suffix != '.log' and f.name not in ('evidence-sha256.json', 'finalized.json')}
(root / 'evidence-sha256.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
headline = dict(complete=True, checks=s['checks_completed'], initial_holds_passed=s['initial_holds_passed'], start_hold_turn_passed=s['modes']['start_hold_turn']['passed'], goal_hold_passed=s['modes']['goal_hold']['passed'], safe_goal_region_arrivals=len(safe), maximum_tilt_deg=s['maximum_tilt_deg'])
(root / 'finalized.json').write_text(json.dumps(headline, indent=2), encoding='utf-8')
print(json.dumps(headline), flush=True)
