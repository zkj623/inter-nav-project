"""Measure the actual 3 nominal distances and both orientation modes of the upper planner.
This diagnostic is separate from the frozen 24 start protocol. No whole-body movement.
"""
from pathlib import Path
from dataset import *
from probe import verify
import datetime
def main():
    spec=verify()
    reports=L/'results/stations'
    reports.mkdir()
    a=Path(os.environ['PRE'])/'results/bcpt07/all/tasks'
    templates=read(L/'results/protocol/template.json')
    diagnostics=[]
    for filename in sorted(a.glob('*.json')):
        q=read(filename)
        p=(q.get('pose_screen')or{}).get('proposal')
        if not p:continue
        h=math.radians(p['base_yaw_deg'])
        rot=np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])
        u=(np.array(p['expected_xy'])-p['stand'])@rot
        v=(np.array(p['expected_xy'])-p['pick'])@rot
        angle=(p['object_yaw_deg']-p['base_yaw_deg'])%360.
        assert abs(v[1])<1e-5 and abs(u[1])<1.e-5 and p['asset']==TARGET
        diagnostics.append(dict(task=q['task'],local=p['key'],orientation=p['orientation'],stand=u[0],pick=v[0],yaw=angle))
    table(reports/'reference.csv',diagnostics)
    public=Path(os.environ['PRE'])/'results/bcpt07/cpu/inputs/basket_woven.npz'
    assert sha(TR/'object_assets/basket_woven.npz')==sha(public)
    assert sha(TR/'generated/g2_crs_omnipicker.urdf')==sha(Path(os.environ['PRE'])/'results/grasp_white01/generated/g2_crs_omnipicker.urdf')
    assert len(diagnostics)==22
    groups=Counter(round(r['yaw'])for r in diagnostics)
    assert groups=={90:11,270:11}
    poses={}
    for angle in [90,270]:
        for dist in ['pick','nominal','stand']:
            d=spec['origin'][0]if dist=='nominal'else float(np.median([q[dist] for q in diagnostics]))
            if dist!='nominal':assert all(abs(t[dist]-d)<1.e-6 for t in diagnostics)
            key=f'station_{dist}_{angle}'
            poses[key]=dict(target_x_m=d,target_y_m=0.,yaw=angle,dx_cm=100*(d-spec['origin'][0]),label=dist)
    save(reports/'protocol.json',dict(scope='paired station mapping only; in the ACT empty fixed-base simulation, not room or wheel motion. One diagnostic per distinct combination, no rate claims.',created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      positions=poses,models=spec['model'],sha256=spec['policy_sha'],template_sha=sha(L/'results/protocol/template.json'),mesh=sha(public),urdf=sha(TR/'generated/g2_crs_omnipicker.urdf'),reference=sha(reports/'reference.csv'),script=sha(Path(__file__))))
    print('diagnostics',len(poses),sha(reports/'protocol.json'))
if __name__=='__main__':main()
