"""Check the direction of contact against actual visible-side geometry.
A top-down free-space proposal alone cannot authorize a mirrored push.
The samples used below are wrist targets, not task labels.
"""
from pathlib import Path
import os,sys,math
import cv2,numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from v1_release import R,ROOT,sha,read,emit,table
from v1_upright import rot
from staging import LIB
from wrist_bound import GravityCompensation
import chair_mesh
def contact(p):
    asset=LIB/'chair_dining.npz'
    with np.load(asset) as z:
        v=z['vertices']@np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    tree=cKDTree(v)
    expected=np.array(p['contact_centers_m'])
    expected[:,:2]-=np.array(p['expected_center_m'])
    data=[]
    for side in [1,-1]:
        for angle in [0,-5,5]:
            targets=expected.copy();targets[:,0]*=side
            targets[:,:2]=targets[:,:2]@rot(angle).T
            d0=tree.query(targets)[0]
            data.append(dict(side=side,adjust_deg=angle,anchor1_mm=1000*d0[0],anchor2_mm=1000*d0[1],max_distance_mm=1000*np.max(d0),candidate=int(np.max(d0)<.025)))
    return data
def outline(arr,links,limits,heading):
    orient=rot(heading);mid=arr.shape[-1]//2
    for key,v in links.items():
        lo=v[:,2].min();hi=v[:,2].max()
        pix=np.rint(v[:,:2]@orient.T/.03).astype('i4')+mid
        assert pix.min()>=0 and pix.max()<arr.shape[-1]
        hull=cv2.convexHull(pix)
        for j,(b,t) in enumerate(limits):
            if lo<=t and hi>=b:cv2.fillConvexPoly(arr[j],hull,1)
def shape(out):
    assert __debug__ and not out.exists() and out.parent==R
    src=R/'one_loop01/plan.json';p=read(src)
    assert sha(src)==read(R/'one_review_loop01/summary.json')['hashes']['plan.json']
    before=R/'runtime_chair10_01/pose.json'
    q=read(before);end=p['proposal']
    anchors=contact(p)
    print('SURFACE',[(x['side'],x['adjust_deg'],round(x['max_distance_mm'],2))for x in anchors],flush=True)
    model=chair_mesh.Review();grav=GravityCompensation()
    limits=read(R/'sweeps01/library.json')['limits']
    def blank():return np.zeros((4,95,95),np.uint8)
    turn=blank();arc=blank();extended=blank();rest=blank()
    record=[];d=p['pitch_delta']
    delta={f'idx0{i+1}_body_joint{i+1}':b for i,b in enumerate(d)}
    for t in np.linspace(0.,1.,81):
        state={n:q.get(n,0.)*(1.-t)+end.get(n,0.)*t+delta.get(n,0.)*math.sin(t*math.pi)for n in sorted(set(q)|set(end))}
        model.go(state)
        none=model.self_hits()
        tau=grav.torques(state,np.eye(4))
        cap=max(abs(v)for k,v in tau.items()if 'body_joint'in k)
        record.append(dict(alpha=t,max_torso_Nm=cap,self_intersection=len(none)))
        links={k:v.vertices() for k,v in model.mesh.items()}
        if t==0.:
            for a in np.linspace(0.,175.,71):outline(turn,links,limits,a)
            outline(rest,links,limits,175.)
        outline(arc,links,limits,175.)
        if t==1.:outline(extended,links,limits,175.)
    out.mkdir()
    np.savez_compressed(out/'bands.npz',turn=turn.astype(bool),arc=arc.astype(bool),extended=extended.astype(bool),rest=rest.astype(bool))
    table(out/'transition.csv',record)
    table(out/'anchors.csv',anchors)
    met=dict(demo=sha(src),origin=sha(before),mesh=sha(LIB/'chair_dining.npz'),envelope=sha(out/'bands.npz'),transitions=sha(out/'transition.csv'),anchors=sha(out/'anchors.csv'),code=sha(Path(__file__)),torque_Nm=max(q['max_torso_Nm']for q in record),samples=len(record),self_intersections=sum(q['self_intersection']for q in record),gap={str(q['side']):q['max_distance_mm'] for q in anchors if q['adjust_deg']==0},physical_execution_authorized=False,scope='Upper-layer screening on an upright 1 kg chair model. Surface samples are vertices, not signed distances or validated contact. Four conservative per-link convex hull height bands. The nominal FK sweep and torque margin do not certify dynamic or contact stability.')
    emit(out/'summary.json',met)
    print('SHAPE',met['self_intersections'],round(met['torque_Nm'],4),[int(z.sum())for z in (rest,turn,arc,extended)],flush=True)
if __name__=='__main__':shape(Path(sys.argv[1]).resolve())
