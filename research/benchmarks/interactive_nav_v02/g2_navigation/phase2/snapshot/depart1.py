drive('withdraw_back',[-.94,-2.18],math.pi/2,vmax=.15)
drive('face_passage',[-.94,-2.18],0,vmax=.07)
save()
intent='voronoi_to_goal'
navigator=G2Navigator(limits,res,current()[2]);pose_planner=PoseGoalPlanner(limits,res);startup_recovery=StartupRecovery(OUT)
settled=0;events=[];best=100.;last_progress=0
for jnav in range(850):
 pos,orn=robot.get_world_pose();yaw=angle(orn);now=jnav*.1;speed=float(np.linalg.norm(robot.get_linear_velocity()));distance=np.linalg.norm(pos[:2]-goal)
 clouds=[];true_returns=[];scanrot=Rotation.from_quat(np.r_[orn[1:],orn[0]]).as_matrix()
 for sensor_index,((mount,nv,nh),directions) in enumerate(zip(sensor_mounts,beams)):
  origin=pos+scanrot@mount;points=[]
  for direction in directions@scanrot.T:
   hit=query.raycast_closest(tuple(origin),tuple(direction),5.)
   if hit.get('hit'):
    actor=str(hit.get('rigidBody',''));collider=str(hit.get('collision',''))
    if actor.startswith('/robot') or collider.startswith('/robot'):continue
    points.append(hit['position']);true_returns.append(hit['position'])
   else:points.append(origin+direction*5.)
  points=np.asarray(points,float).reshape(-1,3);clouds.append(points)
  obs={'position':pos,'orientation':orn,'sensors':{'lidar':{'pointcloud':points,'position':origin,'physics_step':step*10+sensor_index,'min_range':.01,'max_range':5.}}};layers.update(now,obs,[],force=True)
 pts=np.concatenate(clouds) if clouds else np.empty((0,3));visible_returns=np.asarray(true_returns,float).reshape(-1,3)
 if os.environ.get('G2_CALIBRATE')=='1' and now>=2:reason='sensor_calibration_complete';break
 if distance<best-.05:best=distance;last_progress=now
 if speed>.02:last_progress=now
 command=np.zeros(3)
 pose_command=pose_planner.command(layers,pos[:2],yaw,goal,now) if now>=2 and os.environ.get('G2_STANDBY_CHECK')!='1' else None
 if now>=2:
  recovery_command=startup_recovery.command(layers,pos[:2],yaw,visible_returns,pose_planner,now)
  if recovery_command is not None:pose_command=recovery_command
 navigator.path=[xy for xy,a in pose_planner.route];navigator.kind=pose_planner.route_kind if pose_planner.route else 'wait';navigator.reason=pose_planner.status;navigator.target=pose_planner.route[-1][0] if pose_planner.route else None
 if pose_command is not None:
  command=pose_command;navigator.path=[xy for xy,a in pose_planner.route];navigator.kind=pose_planner.route_kind;navigator.reason=pose_planner.status;navigator.target=pose_planner.route[-1][0] if pose_planner.route else None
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
