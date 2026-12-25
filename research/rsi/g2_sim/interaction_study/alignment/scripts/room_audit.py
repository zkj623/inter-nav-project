"""Replay and audit only the separately marked S01 fixed-base room transfer."""
import sys,os,math
from pathlib import Path
from dataset import *
from score import score
from robust_camera import feature
R=L/'results'
def main(job):
    root=R/job
    d=read(root/'summary.json');trial=root/'trials'/d['trial']
    a=read(trial/'result.json')
    assert all(d[k]==v for k,v in score(trial,d['episode'],d['sha256']).items())
    assert a['source_sha256']==d['runner'] and d['sha256']==read(R/'protocol/protocol.json')['policy_sha']
    assert a['robot_fixed_to_world'] and a['object_attachment'] is False
    assert a['policy_evaluation']['execute_steps']==10 and a['policy_evaluation']['adapter_sha256']==sha(X/'lite/xy_policy.py')
    assert a['room_condition']['task']=='S01-T08'
    t=read(trial/'samples.json')
    assert max(math.dist(w['base_position'],[0,0,.04])for w in t)<.001
    meta=read(R/'room_s01t08_v2/meta.json')
    assert meta['prepared']==a['room_condition']['stage']==sha(R/'room_s01t08_v2/room.usdc')
    site=meta['actors'][0]
    assert math.dist(a['settled_room_target'][:2],site['xyz'][:2])<.01
    m=read(R/'room_s01t08_v2/materials.json')
    assert not m['changed_physics_materials']and not m['missing_texture_files']and not m['incorrect_visual_bindings']
    pose=read(R/'gate/tasks/S01-T08.json')
    assert pose['status']=='review_nominal_in_simulation'
    entry=dict(task='S01-T08',experiment=job,local_id=pose['track'],actor=site['path'].split('/')[-1],
            nominal_x_m=pose['nominal_xy_m'][0],nominal_y_m=pose['nominal_xy_m'][1],
            world_yaw_deg=pose['nominal_yaw_deg'],initial_match_mm=site['dist']*1000,scene_sha=meta['source'],
            colliders=meta['colliders'],mesh_bindings=m['meshes_and_subsets_bound'],missing_textures=len(m['missing_texture_files']),
            changed_physics_materials=len(m['changed_physics_materials']),room_points=a['room_extra'],room_support=a['room_support'],
            complete=int(d['complete_success']),strict=int(d['strict_3s_hold']),terminal=int(a['success']),
            passed=int(d['complete_success']and not a['room_extra']),calls=d['policy_calls'],nonhand=int(d['nonhand_collision']),
            max_lift_m=d['max_lift_m'],first_hold_end_s=d['first_hold_end_s'],failure=d['failure']or'',
            frames=len(t),seconds=t[-1]['t'],controller=d['runner'],checkpoint=d['sha256'],
            scope='fixed-base task handoff only')
    image=cv2.imread(str(trial/'head_front_raw_probe.jpg'))
    photo=[]
    truth=(np.array(a['settled_room_target'][:2])-[.6224804993192541,0.])*100
    for name,cal in [('fixed',R/'data01/camera.json'),('rank',R/'photo01/rank.json')]:
        est=apply(read(cal),feature(image,name))
        good=np.isfinite(est).all()
        photo.append(dict(job=job,method=name,valid=int(good),x_cm=est[0]if good else '',y_cm=est[1]if good else '',
                     actual_x_cm=truth[0],actual_y_cm=truth[1],error_mm=math.dist(est,truth)*10 if good else ''))
    table(L/'reports'/('room_'+job+'.csv'),[entry])
    table(L/'reports'/('domain_'+job+'.csv'),photo)
    print('room',[(k,v)for k,v in entry.items()if k not in ['controller','checkpoint','scene_sha']])
    print('domain',photo)
if __name__=='__main__':main(sys.argv[1])
