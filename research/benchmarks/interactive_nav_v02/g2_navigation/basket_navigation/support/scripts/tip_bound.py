"""Conservative necessary height test for the two G2 link4 gripper pads.
Uses the URDF and collision vertices. No learned category, dynamics or GT pose.
"""
import os,sys,math,json,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from wrist_bound import GravityCompensation,formula
from contact_regions import catalog,anchors
from pose_eval import write_csv
ROOT=Path(os.environ['ROOT']);R=ROOT/'results'
URDF=R/'grasp_white01/generated/g2_crs_omnipicker.urdf'
def read(p):return json.loads(p.read_text())
def meshes():
    tree=ET.parse(URDF);out={}
    for side in ['l','r']:
        for digit in ('inner','outer'):
            name=f'gripper_{side}_{digit}_link4'
            part=tree.find("./link[@name='"+name+"']")
            assert len(part.findall('collision'))==1
            origin=part.find('collision/origin')
            for key in ('xyz','rpy'):assert np.allclose(np.fromstring(origin.get(key),sep=' '),0)
            m=part.find('collision/geometry/mesh')
            assert np.allclose(np.fromstring(m.get('scale','1 1 1'),sep=' '),1)
            f=Path(m.get('filename'))
            V=np.unique(trimesh.load(f,process=False).vertices,axis=0)
            out[name]=(V,hashlib.sha256(f.read_bytes()).hexdigest())
    return out
def corners(k,parts,n=1025):
    # Triangle inequality works independently of the finger-linkage constraints.
    # For the tighter mimic-URDF bound add a Lipschitz allowance between samples.
    by_child={j['child']:j for j in k.joints}
    dofs={s:by_child['gripper_'+s+'_inner_link1'] for s in ['l','r']}
    limits={(d['lower'],d['upper']) for d in dofs.values()}
    assert len(limits)==1
    lo,hi=next(iter(limits));interval=(hi-lo)/(n-1)
    stats={}
    for name,(V,digest) in parts.items():
        side=name.split('_')[1]
        link=name;wrist='arm_'+side+'_link6'
        radius=float(np.linalg.norm(V,axis=1).max());speed=0.;chain=[]
        while link!=wrist:
            j=by_child[link]
            if j['kind']=='revolute' and j['child']=='arm_'+side+'_link7':
                # Joint 7 rotates around the wrist center, preserving all radii.
                assert np.linalg.norm(j['origin'][:3,3])<1e-10
            elif j['kind']=='revolute':
                factor=1
                if j['mimic']:
                    assert j['mimic']['joint']==dofs[side]['name']
                    factor=abs(float(j['mimic'].get('multiplier',1.)))
                else:assert j['name']==dofs[side]['name'],j['name']
                speed+=factor*radius*np.linalg.norm(j['axis'])
            else:assert j['kind']=='fixed'
            radius+=np.linalg.norm(j['origin'][:3,3])
            chain.append(j['name']);link=j['parent']
        stats[name]=dict(sha256=digest,chain=chain,collision_vertices=len(V),arbitrary_angle_max_m=float(radius+.00001),lipschitz_m_per_rad=float(speed),pad_sampled_m=0.,allowance_m=float(speed*interval/2+.00001))
    for value in np.linspace(lo,hi,n):
        pose=k.fk({d['name']:float(value) for d in dofs.values()})
        for name,(V,_) in parts.items():
            side=name.split('_')[1]
            p=pose[name]
            x=V@p[:3,:3].T+p[:3,3]-pose['arm_'+side+'_link6'][:3,3]
            r=float(np.linalg.norm(x,axis=1).max())
            if r>stats[name]['pad_sampled_m']:stats[name].update(pad_sampled_m=r,angle_rad=float(value))
    for x in stats.values():
        x['mimic_max_m']=x['pad_sampled_m']+x['allowance_m']
        assert x['mimic_max_m']<=x['arbitrary_angle_max_m']
    return dict(links=stats,q_range_rad=[lo,hi],n=n,**{k:max(s[k] for s in stats.values()) for k in ['mimic_max_m','arbitrary_angle_max_m']})
def run(data,dest):
    dest.mkdir();g=GravityCompensation();f=formula(g);pads=corners(g.k,meshes())
    h0=.04
    limits={key+'_'+model:row['min_mean_wrist_z_m']+h0-pads[model+'_max_m'] for key,row in f['bounds'].items() for model in ('arbitrary_angle','mimic')}
    def test(z):
        fields={}
        for key,limit in limits.items():
            gap=1000*(limit-z)
            fields.update({key+'_shortfall_mm':gap,key+'_reject_center':int(gap>0),key+'_reject_25mm':int(gap>25+1e-5)})
        return fields
    assets=[]
    for a in sorted(catalog()):
        z=float(anchors(a)[:,2].mean())
        assets.append(dict(asset=a,mean_local_z_m=z,**test(z)))
    instances=[]
    for path in sorted(data.glob('S??-T??.json')):
        packet=read(path)
        for step in packet['sequence']:
            h=np.asarray(step['contact_regions_world_m'])[:,:,2].mean(axis=1)
            instances.append(dict(task=path.stem,key=step['key'],asset=step['asset'],mean_z_best_m=float(h.max()),mean_z_min_m=float(h.min()),**test(float(h.max()))))
    write_csv(dest/'by_asset.csv',assets);write_csv(dest/'by_action.csv',instances)
    def summary(rows):
        return dict(n=len(rows),**{key:dict(center=sum(z[key+'_reject_center'] for z in rows),within25=sum(z[key+'_reject_25mm'] for z in rows),not_excluded_within25=sorted(set(z['asset'] for z in rows if not z[key+'_reject_25mm']))) for key in limits})
    report=dict(height_above_level_ground_m=limits,root_z_m=h0,arm=f,grippers=pads,asset_screen=summary(assets),action_screen=summary(instances),scope='Necessary geometric conditions under upstream upright constraints for one link4 pad on each hand to touch two proposed anchor centers, or approach within 25 mm of both. Mean z bound allows arbitrary wrist, elbow, hand assignment and heading. Negative gap never implies feasibility. arbitrary_angle permits independently rotating gripper joints. mimic assumes ideal URDF coupling. Static variants also assume gravity of robot links only and adjacent pitch torque limits, no load or contact wrench. Assets use an upright object with origin at z=0. Action rows use the highest mean of the delivered pose hypotheses in the static view. No authorization.')
    (dest/'summary.json').write_text(json.dumps(report,indent=2))
    print('heights',limits,flush=True)
    for key in ('asset_screen','action_screen'):print(key,{k:(v['center'],v['within25']) for k,v in report[key].items() if k!='n'},flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
