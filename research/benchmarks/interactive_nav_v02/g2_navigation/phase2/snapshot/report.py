import base64,os,math,json,sys
from pathlib import Path
import numpy as np
def load(f):
 return json.loads(Path(f).read_text())
v=Path(os.environ['Y'])/'S01'
g=np.load(v/'evaluation_grid.npz')
a=Path('S01-T08/trial1')
b=Path('S01-T10')
t8=load(a/'trajectory.json');t10=load(b/'trajectory.json');r10=load(b/'navigation-audit.json')
assert r10['passed']
tasks=load(v/'episodes.json')['tasks']
pack=dict(origin=g['origin'].tolist(),w=g['floor'].shape[1],h=g['floor'].shape[0],image=base64.b64encode((v/'map.png').read_bytes()).decode())
def fmt8(p):
 for prefix,label in [('settle','起点静置'),('navigate_to_turn','行驶至通道口'),('turn','对准篮子'),('dock','精确接近'),('unfold','展开双臂'),('descent','下探'),('align','手臂对位'),('approach','手爪靠近'),('close','闭合夹爪'),('contact','调整接触'),('lift','提起'),('hold','悬空保持'),('carry_back','带载后退'),('carry_turn','带载转向'),('carry_forward','带载前移'),('pre_place','放置前稳定'),('lower','下放'),('release','松开夹爪'),('withdraw_back','退离放置区'),('withdraw','撤回双臂'),('stand_up','抬起躯干'),('fold','收回双臂'),('place_hold','放置后静置'),('face_passage','对准通道'),('voronoi','在线导航')]:
  if p.startswith(prefix):return label
 return p
def marks(rows,parts):
 return [[0,'起点']]+[[next(i for i,a in enumerate(rows) if a[8]==name),name]for name in parts if any(a[8]==name for a in rows)]+[[len(rows)-1,'结束']]
def slim(rows):
 return [[round(float(x),5) if isinstance(x,(float,int)) else x for x in r] for r in rows]
rows=slim([[r['t'],*r['base'],r['goal_m'],*r['basket'],('提起时篮子接触底盘' if 49.2<=r['t']<=55.5 else '收臂接触墙与鞋柜' if 103.3<=r['t']<=104.6 else fmt8(r['phase']))] for r in t8])
pathlength=lambda t:sum(math.dist(b['base'][:2],c['base'][:2])for b,c in zip(t,t[1:]))
quiet=all(r['goal_m']<=.5 and r['speed']<.03 and r['angular']<.05 for r in t8[-10:])
assert max(abs(math.dist(r['base'][:2],tasks[7]['goal_position_m'][:2])-r['goal_m'])for r in t8)<1e-5
hold=[r for r in t8 if r['phase']=='hold']
stable=[r for r in t8 if r['phase']=='place_hold']
carried=[r for r in t8 if r['phase'].startswith('carry_')]
height0=t8[10]['basket'][2]
init=t8[10]['basket'][:2];final=t8[-1]['basket'][:2]
metrics=dict(task='S01-T08',scope='scripted approach and handling with known basket pose, measured physics; goal leg uses online Voronoi',duration_s=t8[-1]['t'],goal_distance_m=t8[-1]['goal_m'],path_m=load(a/"evaluation.json")["sampled_path_length_m"],goal_quiet_10=quiet,hold_samples=len(hold),min_hold_lift_m=min(r['basket'][2]-height0 for r in hold),max_lift_m=max(r['basket'][2]-height0 for r in t8),min_carry_lift_m=min([r['basket'][2]-height0 for r in carried] or [0]),basket_displacement_m=math.dist(init,final),basket_initial_xy=init,basket_final_xy=final,place_drift_m=max([math.dist(r['basket'],stable[0]['basket']) for r in stable] or [0]),robot_max_tilt_deg=max(r['tilt_deg']for r in t8),max_sample_jump_m=max(math.dist(r['base'][:2],s['base'][:2])for r,s in zip(t8,t8[1:])))
(a/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics)
if 'final' in sys.argv:assert quiet and len(stable)>10 and len(hold)==30 and len(carried)>0 and metrics['basket_displacement_m']>1
note='已知 O03 位姿，使用脚本控制接近、双臂提起、带载转向与放置。篮子水平移位 %.2f m，随后使用在线地图和 Voronoi 规划驶向目标。 <b style="color:#a33751">提起时篮子接触底盘（约 49–55 秒），左臂收回时接触墙和鞋柜（约 103–105 秒），未通过无碰撞检查。</b>'%metrics['basket_displacement_m']
pack['eight']=dict(rows=rows,goal=tasks[7]['goal_position_m'],title='S01-T08 · 分阶段联调'+('到达停车' if quiet else '未完成'),note=note,view=[160,215,189,140],focus=next(i for i,r in enumerate(rows)if r[8]=='悬空保持'),marks=marks(rows,['精确接近','提起时篮子接触底盘','悬空保持','带载转向','松开夹爪','收臂接触墙与鞋柜','在线导航']))
rows=slim([[r['t'],*r['position'][:2],r['yaw'],r['distance'],None,None,None,{'wait':'等待','navigate':'导航','explore':'探索'}.get(r['kind'],r['kind'])] for r in t10])
pack['ten']=dict(rows=rows,goal=tasks[9]['goal_position_m'],title='S01-T10 · 纯导航到达停车',note='原版纯导航入口。实测行驶 %.3f m，11 项审计通过。'%r10['actual_path_length_m'],view=[245,125,234,144],focus=0,marks=marks(rows,['探索','导航']))
Path('S01-results.html').write_text(Path('view.html').read_text().replace('__PACK__',json.dumps(pack,ensure_ascii=False,separators=(',',':'))))
