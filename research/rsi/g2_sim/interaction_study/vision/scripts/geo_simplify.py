from vcommon import *
import open3d as o3d
from scipy.spatial import ConvexHull
dest=V/'assets/projection'
dest.mkdir(exist_ok=True)
files=sorted((TR/'robot_assets').glob('*.npz'))+[TR/'object_assets/basket_woven.npz']
tot=0
for p in files:
 z=np.load(p)
 v=z['vertices'].astype(float);f=z['faces'].astype('i4')
 n=5000 if p.stem=='basket_woven'else 500 if 'gripper_' in p.stem else 650
 mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f))
 mesh.remove_duplicated_vertices();mesh.remove_duplicated_triangles();mesh.remove_degenerate_triangles()
 if len(mesh.triangles)>n:
  mesh=mesh.simplify_quadric_decimation(n)
 mesh.remove_unreferenced_vertices()
 tot+=len(mesh.triangles)
 np.savez(dest/p.name,vertices=np.asarray(mesh.vertices,dtype='f'),faces=np.asarray(mesh.triangles,dtype='i4'),sha=sha(p))
print('triangles',len(files),tot)
