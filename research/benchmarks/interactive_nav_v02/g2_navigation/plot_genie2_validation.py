"""Render measured endpoint outcomes and anomaly traces from recorded evidence."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--template', type=Path, required=True)
a = ap.parse_args()
root = a.out
summary = json.loads((root / 'summary.json').read_text())
assert summary['complete']
rows = {(r['task'], r['mode']): r for r in summary['rows']}
safe = set(summary['goal_region_safe_arrival_demonstrated_tasks'])
fig, axes = plt.subplots(5, 2, figsize=(15, 15), constrained_layout=True)
for i, ax in enumerate(axes.flat, 1):
    tasks = [f'S{i:02d}-T{j:02d}' for j in range(1, 11)]
    values = np.asarray([[rows[(t, 'start_hold_turn')]['initial_hold_passed'], rows[(t, 'start_hold_turn')]['passed'], rows[(t, 'goal_hold')]['passed'], t in safe] for t in tasks], dtype=int).T
    ax.imshow(values, cmap=ListedColormap(['#e9a85c', '#369780']), vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(10), [f'T{j:02d}' for j in range(1, 11)])
    ax.set_yticks(range(4), ['Start hold', 'Start + turn', 'Goal center hold', 'Goal-region stop'])
    ax.set_title(f'S{i:02d}')
    for (y, x), v in np.ndenumerate(values):
        ax.text(x, y, 'PASS' if v else 'CHECK', ha='center', va='center', fontsize=7, color='white' if v else '#2e2416')
fig.suptitle('Genie2 physical endpoint checks — 100 tasks\nGreen: passed; orange: failed / safe arrival not demonstrated\nGoal-region stop combines primary and follow-up checks; not full navigation success', fontsize=14)
fig.savefig(root / 'endpoint-results.png', dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
for row, task in enumerate(['S01-T02', 'S03-T01']):
    sid = task.split('-')[0]
    for directory, label, color in [('checks', 'Primary reset', '#d96b3b'), ('confirmations', 'Independent full reset', '#216e96')]:
        record = json.loads((root / directory / sid / f'{task}-start_hold_turn.json').read_text())
        samples = record['samples']
        times = [v['t'] for v in samples]
        tilts = [v['tilt_deg'] for v in samples]
        if record['reason'] == 'unstable':
            times.append(record['time'])
            tilts.append(record['maximum_tilt_deg'])
        axes[row, 0].plot(times, tilts, marker='.' if len(times) < 5 else None, label=f"{label}: max {record['maximum_tilt_deg']:.2f} deg", color=color)
        axes[row, 1].plot([v['t'] for v in samples], [100 * v['drift_m'] for v in samples], label=label, color=color)
    axes[row, 0].axhline(5, color='gray', linestyle='--', linewidth=1, label='5 deg diagnostic limit')
    axes[row, 1].axhline(5, color='gray', linestyle='--', linewidth=1, label='5 cm hold-drift limit')
    for col in range(2):
        axes[row, col].set_title(task + (' — tilt' if col == 0 else ' — XY displacement'))
        axes[row, col].set_xlabel('Simulation time (s)')
        axes[row, col].set_ylabel('Tilt (deg)' if col == 0 else 'Displacement from initial position (cm)')
        axes[row, col].legend(fontsize=8)
        axes[row, col].grid(alpha=.2)
fig.suptitle('Initialization anomalies: primary trial and independent confirmation\nProtective abort at excessive tilt; displacement trace excludes the abort sample', fontsize=13)
fig.savefig(root / 'initialization-anomalies.png', dpi=150)
plt.close(fig)
with (root / 'REPORT.md').open('a', encoding='utf-8') as f:
    f.write('\n## 实测图表\n\n![100 个任务的起终点检查](endpoint-results.png)\n\n图中 CHECK 表示该项未通过或尚未证明安全到达，不能一律解释为整个任务失败。\n\n![初始化异常及独立复核](initialization-anomalies.png)\n')
print('Wrote endpoint-results.png and initialization-anomalies.png')

# Local start maps show why a high-band clearance test can miss low structures.
from matplotlib.patches import Polygon as PatchPolygon
runtime = Path(summary['protocol']['runtime'])
protocol = json.loads((root / 'validation-protocol.json').read_text())
# The template path can be recovered from the trial overlay's robot reference;
# use the preparation artifact recorded alongside the original run.
template = a.template
vertices = np.asarray(json.loads((template / 'g2_collision_footprint.json').read_text())['vertices'])
failed_starts = [r for r in summary['rows'] if r['mode'] == 'start_hold_turn' and not r['initial_hold_passed']]
if failed_starts:
    nrows = (len(failed_starts) + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(15, 5 * nrows), squeeze=False, constrained_layout=True)
    for ax, row in zip(axes.flat, failed_starts):
        sid = row['task'].split('-')[0]
        record = json.loads((root / row['result_file']).read_text())
        grid = dict(np.load(runtime / sid / 'evaluation_grid.npz'))
        low = np.load(root / 'checks' / sid / 'low-obstacle-diagnostic.npz')['blocked']
        values = np.zeros(grid['blocked'].shape)
        values[low.astype(bool)] = 1
        values[grid['blocked'].astype(bool)] = 2
        origin = np.asarray(grid['origin']);res = float(np.asarray(grid['resolution']).reshape(-1)[0])
        h, w = values.shape
        ax.imshow(values, origin='lower', extent=[origin[0]-res/2, origin[0]+(w-.5)*res, origin[1]-res/2, origin[1]+(h-.5)*res], cmap=ListedColormap(['#ffffff', '#e7c295', '#47515b']), vmin=0, vmax=2, interpolation='nearest')
        xy = np.asarray(record['requested_position_m'][:2]);yaw = record['requested_yaw_rad'];c, si = np.cos(yaw), np.sin(yaw)
        poly = vertices @ np.array([[c, si], [-si, c]]) + xy
        ax.add_patch(PatchPolygon(poly, closed=True, fill=False, edgecolor='#168566', linewidth=2))
        ax.arrow(*xy, .55*c, .55*si, width=.012, color='#168566', length_includes_head=True)
        contacts = np.asarray([p['position'][:2] for p in record['contacts'] if p['t'] <= 1.0 and not p['self']])
        if len(contacts):ax.scatter(contacts[:,0], contacts[:,1], s=12, c='#bf332d', alpha=.5)
        ax.set_xlim(xy[0]-1.2, xy[0]+1.2);ax.set_ylim(xy[1]-1.2, xy[1]+1.2);ax.set_aspect('equal')
        ax.set_title(row['task']);ax.set_xlabel('World X (m)');ax.set_ylabel('World Y (m)')
    for ax in list(axes.flat)[len(failed_starts):]:ax.set_visible(False)
    fig.suptitle('Initialization alerts: actual starting footprint and static obstacle projection\nDark: original obstacle grid; tan: low structures (1.5–12 cm); red: first-second physical contacts\nProjection overlap alone does not imply collision; movable objects are omitted from this static map.', fontsize=12)
    fig.savefig(root / 'start-clearance-detail.png', dpi=150);plt.close(fig)
    with (root / 'REPORT.md').open('a', encoding='utf-8') as f:
        f.write('\n![异常起点的局部净空与早期接触](start-clearance-detail.png)\n\n此图仅显示静态结构及机器人起始投影；红点来自初始化前 1 秒的实际接触记录。低矮投影重叠须结合物理证据判断。\n')