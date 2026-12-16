"""Pinned variant: stop within the task's official goal region.

The primary checker remains immutable while its full suite runs. This launcher
binds its exact source hash and changes only local entrance selection and the
parking target radius. Robot assets, dynamics and anomaly thresholds are shared.
"""
import hashlib
from pathlib import Path

BASE_SHA='434106ed66e99df0ca2ea76034289a48cfa417145572880893c00379309c8a81'
base=Path(__file__).with_name('check_genie2_endpoints.py')
assert hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA,'Primary checker changed; review the variant'
source=base.read_text()
source=source.replace('a=ap.parse_args()','a=ap.parse_args();a.modes=["goal_approach"]',1)
begin=source.index('    for offset in [0]+')
end=source.index('    if approach is None:',begin)
source=source[:begin]+'''    stop_radius=max(.05,float(task['goal_tolerance_m'])-.05)
    travel=.75-stop_radius;candidates=[]
    for offset in [0]+[s*i*math.pi/8 for i in range(1,9) for s in (1,-1)]:
     angle=terminal_yaw+offset;direction=np.array([math.cos(angle),math.sin(angle)]);start=goal-.75*direction
     path=[start+t*direction for t in np.linspace(0,travel,13)]
     high=min(gap(point,angle,state) for point in path)
     if high<.025:continue
     low=min(gap(point,angle,state+'_low') for point in path)
     candidates.append(((low>=.025,min(low,.05),-abs(offset)),start,angle,offset,high,low))
    if candidates:
     score,xy,yaw,offset,high,low=max(candidates,key=lambda x:x[0])
     approach={'start_radius_m':.75,'stop_target_radius_m':stop_radius,'planned_motion_m':travel,'heading_offset_rad':offset,'minimum_screened_gap_m':high,'minimum_low_augmented_gap_m':low,'start_xy_m':xy.tolist()}
'''+source[end:]
assert 'if distance>.06:' in source and 'distance<=.1 and stable' in source
source=source.replace('if distance>.06:','if distance>stop_radius:')
source=source.replace('distance<=.1 and stable',"distance<=task['goal_tolerance_m'] and stable")
source=source.replace('no_0_75m_straight_entrance_with_0_025m_margin','no_screened_straight_entry_into_official_goal_region')
source=source.replace('runner_sha256=code_sha,hard_reset=', 'runner_sha256=code_sha,base_checker_sha256=BASE_SHA,official_goal_region_test=True,hard_reset=')
source=source.replace('Local arrival uses a geometry-screened straight corridor, not a navigation policy.', "Local arrival starts 0.75m from the target and stops inside its official goal tolerance; entrance directions are ranked using low-obstacle diagnostics. This is an endpoint-space test.")
exec(compile(source,str(base),'exec'),globals())
