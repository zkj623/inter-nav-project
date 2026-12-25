"""Common text transforms for the historical generators and offline hash checks."""


def fixed_height(s):
    # Match the median z=0.040400 m of the free-base runs on this S01 floor.
    for old in ('transform((0,0,.04))','Gf.Vec3f(0.,0.,.04)','np.array([0,0,.04])'):
        assert s.count(old)==1
        s=s.replace(old,old.replace('.04','.0404'))
    s=s.replace("result['training_scope']=","result['anchor_m']=.0404\n    result['training_scope']=")
    return s


def per_room(s, original):
    assert s.count('room_s01t08_v2')==1 and s.count(original)==1
    s=s.replace("Path(os.environ['LAB'])/'results/room_s01t08_v2'","Path(os.environ['LAB'])/'results'/os.environ['OVERLAY']")
    s=s.replace("'"+original+"'","os.environ['OVERLAY_SHA']")
    s=s.replace("target_path=='/World/Objects/O03'","target_path in ['/World/Objects/O01','/World/Objects/O02','/World/Objects/O03']")
    s=s.replace('original GRScenes S01 environment','original GRScenes environment').replace('ACT_S01_RELATIVE','ACT_ROOM_RELATIVE')
    return s


def as_open_loop(s):
    assert s.count('from xy_policy import Recorder')==1
    s=s.replace('from xy_policy import Recorder','from reference_policy import Recorder').replace('DISABLED: learned policy only','DISABLED: replay of stationary reference commands; zero ACT calls')
    return s
