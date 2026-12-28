"""Known-map G2 interaction screening. No simulator or evaluation labels in the planner."""
from dataclasses import dataclass, asdict
from itertools import combinations,permutations
from functools import lru_cache
from pathlib import Path
import json,os,math
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import cv2
cv2.setNumThreads(1)
R=0.025
FOUR=ndi.generate_binary_structure(2,1)
EIGHT=np.ones((3,3),bool)
PUSH={'chair_wheeled','chair_dining'}
DEFER={'stool_small'}
def screen_skill(asset):
    if asset in DEFER: return 'request_skill_review'
    if asset in PUSH: return 'push_probe_only'
    return 'bimanual_lift_test_required'

@dataclass(frozen=True)
class Instance:
    key:str
    asset:str
    xy:tuple
    yaw:float
    park:tuple

@lru_cache(maxsize=256)
def kernels(meshfile, yaw):
    with np.load(meshfile) as z:
        points=z['vertices'].copy()
        faces=z['faces']
    a=np.radians(yaw); c,s=np.cos(a),np.sin(a)
    points[:,:2]=points[:,:2]@np.array([[c,s],[-s,c]])
    n=int(np.ceil(np.abs(points[:,:2]).max()/R))+24
    tri=points[faces]
    keep=(tri[:,:,2].max(1)>.12)
    def mask(h,radius):
        img=np.zeros((2*n+1,2*n+1),np.uint8)
        for p in np.rint(tri[keep&(tri[:,:,2].min(1)<h), :,:2]/R+n).astype(np.int32):
            cv2.fillConvexPoly(img,p,1)
        if not img.any(): raise ValueError('No physical geometry '+str(meshfile))
        return ndi.distance_transform_edt(img==0)*R<=radius
    return dict(optimistic=mask(.4,.25),nominal=mask(1.8,.36),fit=mask(1.8,.05))

def stamp(shape, mask, cell):
    y,x=cell
    a,b=np.array(mask.shape)//2
    y0,y1=max(0,y-a),min(shape[0],y+a+1)
    x0,x1=max(0,x-b),min(shape[1],x+b+1)
    out=np.zeros(shape,bool)
    if y1>y0 and x1>x0:out[y0:y1,x0:x1]=mask[y0-y+a:y1-y+a,x0-x+b:x1-x+b]
    return out

def shortest_route(free,start,goal):
    """8-connected metric, diagonal edge only if both lateral cells are free."""
    cells=np.argwhere(free)
    ids=np.full(free.shape,-1,dtype=np.int32)
    ids[free]=np.arange(len(cells))
    if not free[start] or not free[goal]:return None,None
    rows=[];cols=[];costs=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        y=cells[:,0]+dy;x=cells[:,1]+dx
        idx=np.flatnonzero((x>=0)&(x<free.shape[1])&(y>=0)&(y<free.shape[0]))
        dest=ids[y[idx],x[idx]]; keep=dest>=0
        if dy and dx:keep &= free[cells[idx,0],x[idx]] & free[y[idx],cells[idx,1]]
        src=idx[keep];dst=dest[keep]
        rows.extend((src,dst));cols.extend((dst,src))
        costs.extend([np.full(len(src),R*math.hypot(dx,dy))]*2)
    g=coo_matrix((np.concatenate(costs),(np.concatenate(rows),np.concatenate(cols))),shape=(len(cells),)*2).tocsr()
    a,b=ids[start],ids[goal]
    dist,pred=dijkstra(g,indices=a,return_predecessors=True)
    if not np.isfinite(dist[b]):return None,None
    path=[b]
    while path[-1]!=a:path.append(pred[path[-1]])
    return float(dist[b]),cells[path[::-1]]

class Scene:
    def __init__(self,static,objects,library):
        # Static data contains no rasterized dynamic-object placements.
        self.origin=np.array(static['origin'])
        self.base={k:static[k].copy() for k in ['nominal','optimistic','blocked']}
        assert abs(float(static['resolution'])-R)<1e-7
        self.items=objects
        self.masks=[]
        self.cache={}
        self.labels={}
        self.options=[k for n in range(len(objects)+1) for k in combinations(range(len(objects)),n)]
        for obj in objects:
            ker=kernels(str(Path(library)/(obj.asset+'.npz')),round(obj.yaw,3))
            self.masks.append([{name:stamp(self.base['nominal'].shape,v,self.cell(xy)) for name,v in ker.items()} for xy in [obj.xy,obj.park]])
    def cell(self,xy):
        c=tuple(np.rint((np.array(xy)[:2]-self.origin)/R).astype(int)[::-1])
        if any(k<0 or k>=n for k,n in zip(c,self.base['nominal'].shape)): raise ValueError('Outside map')
        return c
    def world(self,cells):
        return self.origin+np.array(cells)[...,::-1]*R
    def state(self,indices,mode):
        key=(tuple(sorted(indices)),mode)
        if key not in self.cache:
            free=self.base[mode].copy()
            for i,m in enumerate(self.masks): free &= ~m[int(i in indices)][mode]
            self.cache[key]=free
            # Four component connectivity is equivalent to no-corner-cutting connectivity.
            self.labels[key]=ndi.label(free,EIGHT if mode=='optimistic' else FOUR)[0]
        return self.cache[key],self.labels[key]
    def connects(self,indices,s,t,mode='nominal'):
        labels=self.state(indices,mode)[1]
        return bool(labels[s] and labels[s]==labels[t])
    def reachable_approach(self,prev,s,i):
        """Reachable center near object, not proof of gripper IK or transport."""
        labels=self.state(prev,'nominal')[1]
        if not labels[s]:return None
        y,x=self.cell(self.items[i].xy); y0=max(0,y-42);x0=max(0,x-42)
        candidates=np.argwhere(labels[y0:y+43,x0:x+43]==labels[s])+[y0,x0]
        if not len(candidates):return None
        delta=candidates-[y,x]; d=np.linalg.norm(delta,axis=1)*R
        ok=(d>=.52)&(d<=1.02)
        cost=np.abs(d-.72)+.03*R*np.linalg.norm(candidates-s,axis=1)
        # Reject an approach on the far side of a wall.
        for j in np.argsort(cost+100*~ok)[:80]:
            if not ok[j]:break
            line=np.rint(np.linspace(candidates[j],[y,x],50)).astype(int)
            if self.base['blocked'][tuple(line.T)].any():continue
            q=self.world(candidates[j]); v=np.array(self.items[i].xy)-q
            return [float(q[0]),float(q[1]),float(math.atan2(v[1],v[0]))]
        return None
    def order_cost(self,indices,s):
        # Separate screening: no grasp/transport is certified here.
        out=[]
        for order in permutations(indices):
            prev=[];probes=[];penalty=0
            for i in order:
                q=self.reachable_approach(prev,s,i)
                m=self.masks[i][1]['fit']
                park_ok=not (m&self.base['blocked']).any() and all(not (m&self.masks[j][int(j in prev)]['fit']).any() for j in range(len(self.items)) if j!=i)
                penalty+=float(q is None)+float(not park_ok)
                probes.append(dict(key=self.items[i].key,approach_xyyaw=q,parking_clear=park_ok))
                prev.append(i)
            out.append((penalty,order,probes))
        return min(out)
    def search(self,s,t,mode='nominal'):
        candidates=[]
        for ids in self.options:
            if candidates and len(ids)>candidates[0][0][0]:break
            if self.connects(ids,s,t,mode):
                penalty,order,probes=self.order_cost(ids,s)
                unsupported=sum(self.items[i].asset in PUSH|DEFER for i in ids)
                transfer=sum(math.dist(self.items[i].xy,self.items[i].park) for i in ids)
                candidates.append(((len(ids),penalty,unsupported,transfer),order,probes))
        if not candidates:return None
        cost,order,probes=min(candidates)
        return dict(ids=list(order),approaches=probes,flags=int(cost[1]),long_distance_unsupported=int(cost[2]),straight_transfer_m=float(cost[3]))
    def answer(self,start,goal,show_path=False):
        s,t=self.cell(start),self.cell(goal)
        distance,path=shortest_route(self.base['nominal'],s,t)
        if path is None:raise ValueError('No static route in floor plan')
        direct=[i for i,m in enumerate(self.masks) if m[0]['nominal'][tuple(path.T)].any()]
        nearest=[int(np.argmin([math.dist(o.xy,start) for o in self.items]))] if direct else []
        lower=self.search(s,t,'optimistic')
        plan=self.search(s,t,'nominal')
        result=dict(intersect=direct,nearest=nearest,optimistic=lower,nominal=plan,static_shortest_m=distance)
        if plan is not None:
            ids=plan['ids']
            route_m,route=shortest_route(self.state(ids,'nominal')[0],s,t)
            result.update(nominal_path_m=route_m,skills=[screen_skill(self.items[i].asset) for i in ids])
            if show_path:result.update(route_xy_m=self.world(route).round(4).tolist(),static_xy_m=self.world(path).round(4).tolist())
        if not plan:result['action']='request_new_view_or_replan'
        elif not plan['ids']:result['action']='navigate'
        elif plan['flags']:result['action']='recheck_approach_or_parking'
        elif plan['long_distance_unsupported']:result['action']='request_skill_review'
        else:result['action']='inspect_and_verify_ik'
        return result
