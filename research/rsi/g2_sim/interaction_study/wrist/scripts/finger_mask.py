"""Calibrate an occlusion mask with the gripper open. No room data or evaluated trials."""
from vcommon import *
from rim_common import Rig
import project,cv2
def mask():
    project.initialize()
    src=read(R/'station_nominal_90_v1/init/basket_woven.json')['plans'][0]
    g=Rig(V/'assets')
    q=src['q_start'].copy();q.update(src['fixed_body'])
    mat=np.eye(4);mat[2,3]=.0404
    fk=project.kin.fk(q,mat)
    wrist=[fk[project.rig[n][0]['parent']]@project.rig[n][1]for n in cams[1:]]
    output=[]
    keys=read(X/'runs/wb19c/stats.json')['joint_names']
    print('grip start',[(n,q[n])for n in keys[-2:]])
    for i,tag in enumerate(('l','r')):
        M=np.zeros((224,224),'u1')
        depth=np.zeros((224,224),'f')
        for key,v in project.segments:
            if not key.startswith('gripper_'+tag+'_'):continue
            u=fk[key]
            xyz=v@u[:3,:3].T+u[:3,3]
            uv=g.pixels(i,wrist[i],xyz)
            uv[:,:2]+=.5
            uv=np.require(uv,dtype='f',requirements=['C'])
            t=np.array(np.load(V/('assets/projection/'+key+'.npz'))['faces'],order='C',dtype=np.int32)
            labels=np.ones(len(t),np.int32)
            project.paint(uv.ctypes.data,t.ctypes.data,len(t),labels.ctypes.data,depth.ctypes.data,M.ctypes.data,224,224)
        output.append(M)
        n,lab,stats,c=cv2.connectedComponentsWithStats(M)
        print(tag,round(M.mean(),4),[a.tolist()for a in stats[1:]if a[4]>50][:6])
    np.save(V/'assets/mask_open.npy',np.stack(output))
if __name__=='__main__':mask()
