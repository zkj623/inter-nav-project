"""Compile constant calibration from source URDF, CAD and camera calibration, not evaluation states."""
from vcommon import *
import project
from scipy.spatial.transform import Rotation
sys.path.append(str(V/'spatial/scripts'))
from dual_ik import PairIK
def build():
    project.initialize()
    k=project.kin
    plan=read(R/'station_nominal_90_v1/init/basket_woven.json')['plans'][0]
    ref=plan['q_start'].copy();ref.update(plan['fixed_body'])
    ik=PairIK(read(V/'spatial/policies/arms.json'))
    base=np.eye(4);base[2,3]=.0404
    transforms=[];intr=[];dist=[]
    for i,name in enumerate(cams[1:]):
        sp,m,c=project.rig[name];fk=k.fk(ref,base)
        EE=fk['arm_'+('l','r')[i]+'_end_link']@np.array(plan['tcp'])
        transforms.append(np.linalg.inv(EE)@fk[sp['parent']]@m)
        intr.append([sp[p]for p in ('fx','fy','cx','cy')])
        dist.append(c)
    for phase in ['q_start','q_grasp','q_lift']:
        q=(plan[phase][-1] if isinstance(plan[phase],list)else plan[phase]).copy();q.update(plan['fixed_body'])
        pose,_=ik.forward(np.array([[q[n] for n in ik.names]]).reshape(1,2,7))
        pose[:,: ,2,3]+=.0404
        fk=k.fk(q,base)
        for i,name in enumerate(cams[1:]):
            sp,m,c=project.rig[name]
            true=fk[sp['parent']]@m
            assert np.max(abs(pose[0,i]@transforms[i]-true))<1e-6
    mdl=np.load(V/'assets/projection/basket_woven.npz')
    v=np.asarray(mdl['vertices'],dtype='f')@np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]],dtype='f')
    normal=np.array([.6224805,0.,-.00036])
    assert np.linalg.norm(normal[:2]-np.array(plan['object_position'][:2]))<.0001
    output=V/'assets/rig.npz'
    assert not output.exists()
    np.savez_compressed(output,eye=np.stack(transforms),K=np.array(intr),D=np.array(dist),origin=normal,xyz=v,
        tris=np.asarray(mdl['faces'],dtype=np.int32),source=np.array(['upright fixed floor yaw90','source geometry, no evaluated room'])
    )
    print('xyz',v.min(0),v.max(0));print('view',np.round(np.stack(transforms),4))
    print('build',sha(output))
if __name__=='__main__':build()
