"""Relocate one unstable parking pose, preserving all initial object poses."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import upgrade_connectivity as uc
uc.R=.03
from diversify_tasks_adjusted import sample

def main():
    ap=argparse.ArgumentParser()
    for key in ('runtime','layouts','objects'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--scene',required=True);ap.add_argument('--instance',required=True);ap.add_argument('--minimum-clearance',type=float,default=.55)
    a=ap.parse_args();folder=a.runtime/a.scene;d=json.loads((folder/'episodes.json').read_text());g=dict(np.load(folder/'evaluation_grid.npz'));items=d['objects'];r=.03
    kernels={(o['asset_id'],o['yaw_deg']):uc.asset_kernels(a.objects/(o['asset_id']+'.npz'),o['yaw_deg']) for o in items}
    idx=next(i for i,o in enumerate(items) if o['instance_id']==a.instance);obj=items[idx];kk=kernels[obj['asset_id'],obj['yaw_deg']]
    clear=ndi.distance_transform_edt(~g['blocked'])*r;shape=clear.shape
    points=np.argwhere(clear>=a.minimum_clearance);points=points[(points[:,0]%3==0)&(points[:,1]%3==0)]
    occupied=np.zeros(shape,bool)
    for i,o in enumerate(items):
        for field in ('cell','parking_cell'):
            if i==idx and field=='parking_cell':continue
            occupied|=uc.stamp(shape,kernels[o['asset_id'],o['yaw_deg']]['fit'],o[field])
    labels,_=ndi.label(g['initial_optimistic'],uc.STRUCT);candidates=[]
    for cell in points:
        mask=uc.stamp(shape,kk['fit'],cell)
        if (mask&(occupied|g['blocked'])).any():continue
        trial=copy.deepcopy(items);trial[idx]['parking_cell']=cell.tolist();final=uc.largest(uc.nav_with(g['nominal'],trial,kernels,'nominal',range(3)))
        counts=np.bincount(labels[final&g['initial_nominal']]);counts[0]=0;covered=int((counts*r*r>=.15).sum())
        if covered<3:continue
        score=(covered,float(final.sum())*r*r,-float(np.linalg.norm(cell-np.asarray(obj['parking_cell'])))*r)
        candidates.append((score,cell.tolist(),final))
    for score,cell,final in sorted(candidates,key=lambda x:x[0],reverse=True)[:30]:
        trial=copy.deepcopy(d);o=trial['objects'][idx];o['parking_cell']=cell;o['parking_position_m']=[*(g['origin']+np.asarray(cell)[::-1]*r).tolist(),o['parking_position_m'][2]]
        gg=dict(g);gg['cleared_nominal']=final
        try:trial,report=sample(trial,gg,kernels,endpoint_clearance_m=.46)
        except (AssertionError,RuntimeError):continue
        report['layout_unchanged']=False
        trial.setdefault('parking_repairs',[]).append({'instance_id':a.instance,'previous_position_m':obj['parking_position_m'],'new_position_m':o['parking_position_m'],'minimum_static_clearance_m':a.minimum_clearance,'reason':'previous parked passive settling failed; relocate and rerun geometry/physics'})
        dest=a.layouts/a.scene;dest.mkdir(parents=True,exist_ok=True);uc.dump(dest/'episodes.json',trial);np.savez_compressed(dest/'evaluation_grid.npz',**gg)
        print(a.scene,a.instance,'parking repaired to',o['parking_position_m'],flush=True);return
    raise RuntimeError('No parking candidate preserved task constraints')

if __name__=='__main__':main()
