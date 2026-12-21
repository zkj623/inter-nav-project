from pathlib import Path
import os,re
s=Path(os.environ['G'],'run_g2_holonomic.py').read_text()
sensor=s[s.index('   clouds=[];'):s.index("   if step%120==0:(OUT/'voronoi")]
sensor=re.sub(r'\brot\b','scanrot',sensor).replace('   ',' ',1) if False else re.sub(r'\brot\b','scanrot',sensor)
sensor='\n'.join(line[2:] for line in sensor.splitlines())
h=Path(os.environ['H'])
(h/'depart1.py').write_text('''drive('withdraw_back',[-.94,-2.18],math.pi/2,vmax=.15)
drive('face_passage',[-.94,-2.18],0,vmax=.07)
save()
intent='voronoi_to_goal'
navigator=G2Navigator(limits,res,current()[2]);pose_planner=PoseGoalPlanner(limits,res);startup_recovery=StartupRecovery(OUT)
settled=0;events=[];best=100.;last_progress=0
for jnav in range(850):
 pos,orn=robot.get_world_pose();yaw=angle(orn);now=jnav*.1;speed=float(np.linalg.norm(robot.get_linear_velocity()));distance=np.linalg.norm(pos[:2]-goal)
'''+sensor+'''
 if jnav%10==0:
  print('VORONOI',round(now,2),pose_planner.status,command,flush=True)
  events.append([now,pose_planner.status,list(map(float,command))])
  (sub/'decisions.json').write_text(json.dumps(events))
  (sub/'guidance.json').write_text(json.dumps(getattr(pose_planner,'guidance_records',[])))
 for _ in range(12):tick(command)
 r=trace[-1]
 settled=settled+1 if r['speed']<.03 and r['angular']<.05 and r['goal_m']<=.5 else 0
 if settled>=10:break
 if now-last_progress>25:break
layers.save(sub/'maps')
save()
print('GOAL',settled,summarize(),flush=True)
if settled<10:runpart('fallback'+str(seq))
''')
