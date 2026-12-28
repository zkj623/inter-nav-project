"""Visual cross-check, abstention and 6-DoF packaging. No task labels."""
from pathlib import Path
import json,sys,math
import numpy as np
from pose_eval import vote,periodic
def read(f):return json.loads(f.read_text())
def compose(geo,rgb,clip,refined,dest,scenes):
    dest.mkdir(parents=True,exist_ok=True)
    for sid in scenes:
        name=sid+'.json'
        if (dest/name).exists():continue
        obs=read(geo/name);dets=read(rgb/name);crops=read(clip/name)['fused'];sixd=read(refined/name)
        result=[]
        for i,(q,c,h) in enumerate(zip(obs,crops,sixd,strict=True)):
            m=q['multi'];s=h['primary']
            assert h['asset']==m['asset'] and c['cluster']==h['cluster']==i
            label,votes=vote(q,dets)
            support=[model for model,out in [('dino',label),('clip',c['label'])] if out==m['group']]
            strong=bool(q['accepted'] and m['fit_m']<.006)
            consistent=math.dist(s['xyz_m'][:2],m['xy'])<=.025 and s['normal_world'][2]>math.cos(math.radians(10)) and s['support']>=.85
            notes=[]
            if not strong:notes.append('unknown_geometry_or_low_coverage')
            if not support:notes.append('no_rgb_corroboration')
            if not consistent:notes.append('unstable_pose')
            # Union of possible yaw hypotheses with duplicates within 5 degrees suppressed.
            yaw=s['rpy_deg'][2]%360.;others=[]
            for z in [v['rpy_deg'][2] for v in h['alternatives']]+[m['yaw']]+m['other_yaws_deg']:
                if all(periodic(y,z,360.)>=5. for y in [yaw]+others):others.append(z%360.)
            r=dict(**q)
            r['accepted']=not notes;r['original_accepted']=q['accepted']
            r['multi']=dict(**m)
            if consistent:r['multi'].update(xyz=s['xyz_m'],xy=s['xyz_m'][:2],yaw=yaw,other_yaws_deg=others)
            r['geometry_original']=m
            r['rgb']=dict(dino=label,dino_votes=votes,clip=c['label'],clip_margin=c.get('margin'),corroboration=support)
            r['pose6d']=h
            r['rescan_reasons']=notes
            r['auto_grasp_allowed']=False
            result.append(r)
        (dest/name).write_text(json.dumps(result,indent=2,allow_nan=False))
        print(sid,[(q['multi']['asset'],q['rgb']['corroboration'],q['rescan_reasons']) for q in result],flush=True)
if __name__=='__main__':compose(*map(Path,sys.argv[1:6]),sys.argv[6:])
