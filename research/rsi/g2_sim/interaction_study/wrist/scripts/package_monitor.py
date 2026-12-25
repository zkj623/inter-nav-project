from vcommon import *
import shutil,sys,cv2
D=V/'deploy'
for f in ['self_check.py','check_camera.py']:
    shutil.copyfile(V/'scripts'/f,D/f)
for p,f in [(V/'assets/camera_bias.json','template_calibration.json'),(V/'eval/hand_template.npy','hand_template.npy')]:
    shutil.copyfile(p,D/'assets'/f)
sys.path.insert(0,str(D))
from check_camera import measure
cv2.setNumThreads(1)
out=[]
for p in sorted((V/'eval/sensors').glob('servo_*.npz')):
    for pair in [(0.,0.),(1.,1.),(-1.,-1.)]:
        a=measure(p,D,pair)
        out.append(dict(job=p.stem,test_px=pair[0],status=a['status'],frames=a['frames'],
                   left=a.get('left_px',''),right=a.get('right_px',''),score=a.get('lowest_score',''),gap=a.get('lowest_margin','')))
        print(p.stem,pair[0],a['status'],a['frames'],flush=True)
assert len(out)==24
table(V/'eval/monitor_check.csv',out)
