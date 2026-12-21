"""Offline shortlist for debugging the canonical grasp direction, not policy input."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from basket_grasp import base_pose

def shortlist(root):
    rows=[]
    for ep in sorted(Path(root).glob('S*/episodes.json')):
        d=json.loads(ep.read_text())
        g=dict(np.load(ep.parent/'evaluation_grid.npz'))
        res=float(g['resolution'])
        clr=nd.distance_transform_edt(~g['blocked'])*res
        labels=nd.label(g['initial_nominal'])[0]
        def cell(x,y):
            return tuple(np.rint((np.array([x,y])-g['origin'])[::-1]/res).astype(int))
        for t in d['tasks']:
            ids=t['optimistic_relocation_subset']
            if len(ids)!=1:
                continue
            o=d['objects'][ids[0]]
            x,y,yaw=base_pose(*o['position_m'][:2],math.radians(o['yaw_deg']))
            pose=cell(x,y)
            approach=cell(x-.18*math.cos(yaw),y-.18*math.sin(yaw))
            start=tuple(t['start_cell'])
            if clr[pose]>=.48 and labels[start] and labels[approach]==labels[start]:
                rows.append((t['cleared_route_length_m'],t['id'],o['instance_id'],x,y,yaw,clr[pose]))
    with (root/'starter_tasks.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['reference_m','task','basket','seed_x_m','seed_y_m','seed_yaw_rad','static_clearance_m'])
        writer.writerows(sorted(rows))
    return rows
