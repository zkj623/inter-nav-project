from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,os,hashlib
a=Path('S01-T08/trial1');b=Path('S01-T10')
d=json.load(open(a/'metrics.json'))
assert d['hold_samples']==30 and d['min_hold_lift_m']>.15 and d['min_carry_lift_m']>.15
assert not json.load(open(a/'self-contacts.json'))
raw=Path('interact.log').read_text()
assert 'DONE 1' in raw
report=json.load(open(a/'contact-summary.json'))
print('NON_SUPPORT',[(r['pair'][0],r['pair'][1].split('/')[-3] if '/World/' in r['pair'][1] else r['pair'][1],r['start'],r['end'])for r in report])
summary="""GRScenes v1-test / S01 / 2026-12-21
运行包目录 /data20t/embodied/zkj/grscenes-benchmark-v1-test-basket-woven-20261221/runtime
基线提交 208f92aa432907ab32cd76f78c6e613d5dbe96f4

S01-T10 使用仓库原有纯导航启动器。查看 navigation-audit.json 和 evaluation.json。
S01-T08 是有先验的物理联调。脚本指定 O03、接近目标和搬移路径，使用仿真位姿、双臂 IK 与重力补偿。实际通过轮关节驱动，未绑定物体。放下后退回通道，再从空地图启动在线 Voronoi 规划。
轨迹从 t=0.1 秒起按 10 Hz 保存。独立评估使用 interact.log 的 BEFORE 实测初始样点补齐 t=0，详见 evaluation-input.json。
评估器只核验路径、时间和到达停车。提起期间篮子与底盘接触，左臂收回时接触环境，详见 contact-summary.json。接触步数为仿真物理步编号，采样时刻与其相差若干初始化步。不能计为无碰撞或自主交互成功。
该压缩包仅包含诊断资料。完整接触记录、地图、模型和现场脚本保留于服务器。
"""
with ZipFile('S01-logs.zip','w',compression=ZIP_DEFLATED) as z:
 z.writestr('README.txt',summary)
 for p in ['interact.log','control.log','report.py','contacts_audit.py','evaluate_runs.py','S01-T08/task.json','S01-T08/prepare.log']:
  z.write(p)
 for p in [a,b]:
  for n in ['metrics.json','last.json','guidance.json','decisions.json','evaluation-input.json','trajectory.json','evaluation.json','contact-summary.json','navigation-audit.json','result.json','launch.json','task.json','events.json','source-hashes.json','voronoi-guidance.json','prepare.log','run.log','self-contacts.json']:
   if (p/n).is_file():z.write(p/n)
 for n in ['boot.py','trial1.py','grasp1.py','carry1.py','depart1.py']:
  z.write(n,'diagnostic-code/'+n)
 z.write(Path(os.environ['Y'])/'protocol.json','protocol.json')
