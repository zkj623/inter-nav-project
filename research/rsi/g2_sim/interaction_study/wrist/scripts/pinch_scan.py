"""Estimate the opening at first inner and outer contact using source-only geometry.
Frozen arm postures, symmetric virtual joint closure, no dynamic feedback and no evaluation labels.
"""
from vcommon import *
import time
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(TR),str(TR.parent/'r1lite-collision-deps')]
import fcl
from g2_kinematics import Kinematics
from source_geometry import demos
def bvh(path):
    z=np.load(path)
    obj=fcl.BVHModel()
    obj.beginModel(len(z['vertices']),len(z['faces']))
    obj.addSubModel(z['vertices'].astype('f8'),z['faces'].astype('i4'));obj.endModel()
    return obj
def main():
    t0=time.time()
    a=Kinematics(TR/'generated/g2_crs_omnipicker.urdf')
    plan=read(R/'station_nominal_90_v1/init/basket_woven.json')['plans'][0]
    joints=read(X/'runs/wb19c/stats.json')['joint_names']
    tcp=np.array(plan['tcp']);start=plan['q_start'].copy()
    anchor=np.eye(4);anchor[2,3]=.040
    # Terminal gripper geometry follows its end link under a fixed URDF mimic relation.
    names=[f'gripper_{s}_{u}_link4'for s in ('l','r')for u in ('inner','outer')]
    end=['arm_'+s+'_end_link' for s in ('l','r')]
    links=[bvh(TR/'robot_assets'/(n+'.npz'))for n in names]
    basket=bvh(TR/'object_assets/basket_woven.npz')
    allgeom=[]
    angles=np.arange(-.4,.00001,.0025)
    for z in angles:
        fk=a.fk({**start,joints[14]:z,joints[15]:z},anchor)
        allgeom.append(np.array([np.linalg.inv(fk[end[j//2]])@fk[n] for j,n in enumerate(names)]))
    local=np.stack(allgeom)
    def first(j,T,ob,delta):
        def gap(k):
            pose=T@local[k,j]
            entity=fcl.CollisionObject(links[j],fcl.Transform(pose[:3,:3],pose[:3,3]+delta))
            return float(fcl.distance(entity,ob,fcl.DistanceRequest(),fcl.DistanceResult()))
        lo,hi=0,len(angles)-1
        avail=gap(hi)
        if avail>.00025:return None
        while hi-lo>1:
            mid=(lo+hi)//2
            if gap(mid)<=.00025:hi=mid
            else:lo=mid
        return float(angles[hi])
    out=[]
    for i,k,q,image,obj in demos(range(0,64,3),[77,78]):
        if k==77:continue
        ref={**start,**dict(zip(joints,q))}
        fk=a.fk(ref,anchor)
        tips=np.stack([fk[n]@tcp for n in end])
        center=tips[:,:3,3].mean(0)
        Rmat=Rotation.from_quat(np.roll(obj[3:],-1)).as_matrix()
        ob=fcl.CollisionObject(basket,fcl.Transform(Rmat,obj[:3]))
        width=tips[0,1,3]-tips[1,1,3]
        for direction,sign in enumerate([1.,-1.]):
            for arm in np.arange(-5.,5.1,.5):
                delta=np.array([0.,obj[1]-center[1]+sign*arm*.001,0.])
                ki,ko=[first(j,fk[end[direction]],ob,delta)for j in (2*direction,2*direction+1)]
                out.append(dict(demo=i,k=k,side=('left','right')[direction],outward_mm=arm,spacing_mm=1000*width,
                       center_x_mm=(center[0]-obj[0])*1000,height_mm=tips[direction,2,3]*1000,
                       grip=q[14+direction],inner_rad=ki,outer_rad=ko,gap_rad=ki-ko if None not in (ki,ko)else None))
        if i%12==0:print(i,'x,z,width',round((center[0]-obj[0])*1000,2),round(center[2]*1000,2),round(width*1000,2),'s',round(time.time()-t0,1),flush=True)
    table(V/'eval'/(sys.argv[1]+'.csv'),out)
    for side in ['left','right']:
        print(side,'+ outward, pairs, signed median, MAE rad, median inner/outer')
        for mm in np.arange(-5.,5.1,.5):
            sub=[x for x in out if x['side']==side and x['outward_mm']==mm and x['gap_rad']is not None]
            if not sub:continue
            zz=np.array([[x['gap_rad'],abs(x['gap_rad']),x['inner_rad'],x['outer_rad']]for x in sub])
            print(mm,len(zz),np.round(np.median(zz,axis=0),4),flush=True)
if __name__=='__main__':main()
