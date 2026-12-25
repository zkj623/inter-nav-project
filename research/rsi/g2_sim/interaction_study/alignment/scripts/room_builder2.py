"""Build a separate room runner using a locally authorized, unmodified ACT runner."""
import ast


def room_runner(s, digest, scenes):
    # The historical controller recorded the scene root as a Python literal.
    # repr keeps it a string without storing the site-specific value in the repository.
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(Path(__file__).resolve().parent),str(ROOT)]',
        '''import os,math
ROOT=Path(os.environ['TR']);sys.path[:0]=[str(Path(os.environ['X'])/'lite'),str(ROOT)]
ROOM=Path(os.environ['LAB'])/'results/room_s01t08_v2'
room_info=json.loads((ROOM/'meta.json').read_text())
assert hashlib.sha256((ROOM/'meta.json').read_bytes()).hexdigest()=='DIGEST'
assert hashlib.sha256((ROOM/'room.usdc').read_bytes()).hexdigest()==room_info['prepared']
target_path=room_info['actors'][0]['path']
assert target_path=='/World/Objects/O03'
room_bad=[];room_support=0;room_other_count=0;max_room_impulse=0.
'''.replace('DIGEST',digest))
    sub("    objprim=stage.DefinePrim('/World/TestObject','Xform');objprim.GetReferences().AddReference(str(ROOT/object_folder/(args.asset+'.usdc')))","    # Use the original three dynamic benchmark baskets in the GRScenes layer below.")
    sub("    from home_floor_material import add_wood_floor\n    result['home_floor']=add_wood_floor(stage,ROOT)",'''    # Set only the background and actor layout, before initialization. No post-reset pose writes.
    stage.GetPrimAtPath('/World/defaultGroundPlane').SetActive(False)
    stage.GetRootLayer().subLayerPaths=[str(ROOM/'room.usdc')]
    assert len([p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)])==1
    assert len(list(stage.GetPrimAtPath('/World/Objects').GetChildren()))==3
    result['home_floor']='original GRScenes S01 environment, no training plane'
    result['object_collision_asset']=str(Path(SCENES)/'physics_assets/basket_woven.usdc')
    result['room_condition']={'stage':room_info['prepared'],'actors':room_info['actors'],'task':room_info['task'],'colliders':room_info['colliders'],'pose_source':'predicted local B03, computed ACT nominal station'}
    for entry in room_info['actors']:
        actor=stage.GetPrimAtPath(entry['path'])
        assert UsdPhysics.RigidBodyAPI(actor).GetRigidBodyEnabledAttr().Get()
        assert not UsdPhysics.RigidBodyAPI(actor).GetKinematicEnabledAttr().Get()
        assert abs(UsdPhysics.MassAPI(actor).GetMassAttr().Get()-1.0)<1.e-6
        assert math.dist(UsdGeom.Xformable(actor).ComputeLocalToWorldTransform(0).ExtractTranslation(),entry['xyz'])<1.e-5
    '''.replace('SCENES',repr(str(scenes))))
    s=s.replace("'/World/TestObject'","target_path")
    sub('    def contacts(headers,data):','''    def contacts(headers,data):
        global room_support,room_other_count,max_room_impulse''')
    sub('            object_pair=', '''            u,w=(a,b) if a.startswith('/robot/') else (b,a)
            if u.startswith('/robot/') and not w.startswith(('/robot/',target_path)):
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    pt=data[i];imp=float(np.linalg.norm(pt.impulse))
                    if imp<=.001:continue
                    z=float(pt.position[2]);nz=abs(float(pt.normal[2]))
                    if 'wheel' in u and w.startswith('/World/Environment/') and z<.08 and nz>.70:
                        room_support+=1
                    else:
                        room_other_count+=1;max_room_impulse=max(max_room_impulse,imp)
                        if len(room_bad)<25:room_bad.append(dict(link=u,obstacle=w,step=step,impulse=imp,z=z))
            object_pair=''')
    sub("            if nonhand_contacts and max(x['impulse'] for x in nonhand_contacts)>.001:",'''            if room_other_count:failure=failure or 'ROOM_CONTACT'
            if nonhand_contacts and max(x['impulse'] for x in nonhand_contacts)>.001:''')
    sub('    settled_z=float(obj.get_world_pose()[0][2])','''    settled_z=float(obj.get_world_pose()[0][2])
    measured=np.array(obj.get_world_pose()[0]);print('ACT_S01_RELATIVE',measured,flush=True)
    result['settled_room_target']=measured.tolist()
    if math.dist(measured[:2],objpos[:2])>.010 or abs(settled_z)>.020:raise RuntimeError('mismatched target pose after settling')''')
    sub("    recorder.finish(result)","""    result.update(room_extra=room_other_count,room_support=room_support,max_room_impulse=max_room_impulse,room_contact_sample=room_bad)
    recorder.finish(result)""")
    assert s.count('for control_step in range(round(args.duration*20)):')==1
    assert s.count('tick(plan[\'q_start\'],phase)')==1
    ast.parse(s)
    return s


def main():
    import os
    from dataset import L, X, sha, read
    stage=L/'results/room_s01t08_v2'
    assert read(stage/'meta.json')['task']=='S01-T08'
    digest=sha(stage/'meta.json')
    orig=X/'lite/policy_basket_woven_trial.py'
    assert sha(orig)==read(L/'results/repro01/summary.json')['runner']
    s=room_runner(orig.read_text(),digest,os.environ["G2_SCENES"])
    runner=L/'scripts/room_runner2.py'
    with runner.open('x')as f:f.write(s)
    print('room adaptation',sha(orig),sha(runner))
    app=(L/'scripts/paired.py').read_text()
    app=app.replace("runner=X/'lite/policy_basket_woven_trial.py'","runner=L/'scripts/room_runner2.py'")
    app=app.replace("assert {t['runner_sha256']for t in protocol}=={sha(runner)}","assert sha(runner)=='"+sha(runner)+"'")
    app=app.replace("assert request['protocol']=='66d62dc25a5a11631c5cc44fe3d226299355a36950712aa38041b2d7f419f046'", "assert request['protocol']=='"+digest+"'")
    app=app.replace("L/'scripts/paired.py'", "L/'scripts/room_episode2.py'")
    assert 'request' in app and digest in app
    ast.parse(app)
    with (L/'scripts/room_episode2.py').open('x')as f:f.write(app)


if __name__ == "__main__":
    main()
