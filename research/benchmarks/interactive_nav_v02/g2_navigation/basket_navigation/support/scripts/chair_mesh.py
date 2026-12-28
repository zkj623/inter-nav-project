"""Screen an approach with measured URDF transforms and mesh intersections.
Uses the same adjacent-link exclusion families as the upstream self-check.
FCL triangle surfaces, finite samples, no contact or dynamics inferred.
"""
from chair_aim import K,poses,folded,ROOT,LIB,write,write_csv
import numpy as np,sys,json,os,itertools
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['G2_MODEL_ROOT']).parent/'r1lite-collision-deps'))
import fcl
from scipy.spatial import ConvexHull
from functools import lru_cache
R=ROOT/'results'
M=Path(os.environ['G2_MODEL_ROOT'])/'robot_assets'
def read(p):return json.loads(p.read_text())
def blend(q,u,t):
    return {k:(1-t)*q.get(k,0)+t*u.get(k,0) for k in set(q)|set(u)}
def mat(ori=np.eye(3),shift=(0.,0.,.04)):
    x=np.eye(4);x[:3,:3]=ori;x[:3,3]=shift;return x
def pose(T):return fcl.Transform(np.ascontiguousarray(T[:3,:3]),np.ascontiguousarray(T[:3,3]))
class Surface:
    def __init__(self,p):
        with np.load(p) as d:
            v=np.array(d['vertices'],dtype=np.float64,order='C');f=np.array(d['faces'],dtype=np.int32,order='C')
        self.shape=fcl.BVHModel()
        self.shape.beginModel(len(v),len(f));self.shape.addSubModel(v,f);self.shape.endModel()
        self.fcl=fcl.CollisionObject(self.shape)
        self.hull=v[ConvexHull(v).vertices]
        self.center=(v.min(0)+v.max(0))/2;self.extent=(v.max(0)-v.min(0))/2
        self.goto(np.eye(4))
    def goto(self,T):
        self.T=T;self.fcl.setTransform(pose(T))
        c=T[:3,:3]@self.center+T[:3,3];d=np.abs(T[:3,:3])@self.extent
        self.lo=c-d;self.hi=c+d
    def hits(self,other):
        if (self.hi<other.lo).any() or (other.hi<self.lo).any():return False
        return fcl.collide(self.fcl,other.fcl,fcl.CollisionRequest(),fcl.CollisionResult())>0
    def vertices(self):
        return self.hull@self.T[:3,:3].T+self.T[:3,3]
class Review:
    def __init__(self):
        self.model=K();self.kin=k=self.model.g.k
        self.mesh={p.stem:Surface(p) for p in sorted(M.glob('*.npz')) if p.stem in k.links}
        self.names=list(self.mesh)
        assert len(self.names)>=35
        adj={n:set() for n in k.links}
        for j in k.joints:
            a,b=j['parent'],j['child'];adj[a].add(b);adj[b].add(a)
        for j in k.joints:
            if j['kind']=='fixed':
                a,b=j['parent'],j['child'];more=(adj[a]|adj[b])-{a,b};adj[a]|=more;adj[b]|=more
                for z in more:adj[z]|={a,b}
        def skip(a,b):
            close=b in adj[a] or any(b in adj[c] for c in adj[a])
            head=all(n.startswith('head_') or n=='body_link5' for n in [a,b])
            hand=any(all(n.startswith('gripper_'+s+'_') or n=='arm_'+s+'_link7' for n in [a,b]) for s in 'lr')
            return close or head or hand
        self.pa,self.pb=np.asarray([(i,j) for i,j in itertools.combinations(range(len(self.names)),2) if not skip(self.names[i],self.names[j])]).T
        self.obj={a:Surface(LIB/(a+'.npz')) for a in ['chair_dining','chair_wheeled']}
        self.go(folded())
        print('meshes/pairs/stow',len(self.names),len(self.pa),self.self_hits(),flush=True)
    def go(self,q):
        self.q=q;fk=self.kin.fk(q,mat())
        for name,s in self.mesh.items():s.goto(fk[name])
    def self_hits(self):
        lo=np.asarray([m.lo for m in self.mesh.values()]);hi=np.asarray([m.hi for m in self.mesh.values()])
        a,b=self.pa,self.pb
        maybe=np.all(hi[a]>=lo[b],1)&np.all(hi[b]>=lo[a],1)
        return [(self.names[i],self.names[j]) for i,j in zip(a[maybe],b[maybe]) if self.mesh[self.names[i]].hits(self.mesh[self.names[j]])]
    def chair_hits(self,asset,t):
        obj=self.obj[asset];obj.goto(t)
        return [name for name,x in self.mesh.items() if x.hits(obj)]
    def profile(self,q,asset,T,dist=.18,samples=51,transition=blend):
        first={};home=folded();worst=0.;tilt=0.
        hits={};poses=[]
        for j,u in enumerate(np.linspace(0,1,samples)):
            x=transition(home,q,u);self.go(x);fk=self.model.g.k.fk(x)
            d=self.model.g.torques(x)
            worst=max(worst,float(np.max(abs(np.array(list(d.values())))/self.model.limits)))
            tilt=max(tilt,np.degrees(np.arccos(np.clip(fk['body_link5'][2,2],-1,1))))
            for a,b in self.self_hits():first.setdefault(a+'+'+b,j)
            before=T.copy();before[0,3]+=dist
            for name in self.chair_hits(asset,before):hits.setdefault(name,j)
        return dict(self_first=first,pre_intersection=hits,max_ratio=worst,max_tilt=tilt,samples=samples,backoff=dist)
    def scan(self,asset,T,dist=.18,step=.001,extra=.035):
        first={};all_hits={}
        for j,off in enumerate(np.arange(-dist,extra+step/2,step)):
            cur=T.copy();cur[0,3]-=off
            hits=self.chair_hits(asset,cur)
            for name in hits:first.setdefault(name,float(off))
            if hits:all_hits[round(float(off),5)]=hits
        a={s:min([v for k,v in first.items() if k.startswith('gripper_'+s+'_') and k.endswith('link4')],default=None) for s in 'lr'}
        lat=min([v for k,v in first.items() if not (k.startswith('gripper_') and k.endswith('link4'))],default=None)
        sync=None if None in a.values() else abs(a['l']-a['r'])
        clear=sync is not None and (lat is None or lat>max(a.values())+.005)
        return dict(first=first,tips=a,body=lat,sync_m=sync,pads_first=clear,hit_samples=len(all_hits),step_m=step)
def review(inputdir,dest):
    dest.mkdir();m=Review();rows=[];book=[]
    for f in sorted(inputdir.glob('chair_*.json')):
        info=read(f);a=info['asset'];A=np.array(info['rot'])
        for rec in info['candidates']:
            if not rec['static_within25']:continue
            q=rec['pose'];T=mat(A,rec['object_shift'])
            sweep=m.profile(q,a,T)
            near=m.scan(a,T)
            sl=not sweep['self_first'];arm=not sweep['pre_intersection']
            effort=sweep['max_ratio']<=.8 and sweep['max_tilt']<=20.
            okay=bool(sl and arm and effort and near['pads_first'] and near['sync_m']<=.010)
            row=dict(asset=a,id=rec['id'],error_mm=rec['max_error_mm'],fk_torque=rec['static_empty']['maximum_static_effort_fraction'],peak_ratio=sweep['max_ratio'],max_tilt=sweep['max_tilt'],self_clear=int(sl),pre_clear=int(arm),effort_ok=int(effort),left_m=near['tips']['l'],right_m=near['tips']['r'],first_nonpad_m=near['body'],pad_spread_m=near['sync_m'],pads_first=int(near['pads_first']),both_within10=int(okay))
            details=dict(**row,transform=T,waypoint=rec,sweep=sweep,hits=near,allowed=False)
            rows.append(row);book.append(details)
            print(a,rec['id'],'self',len(sweep['self_first']),'pre',len(sweep['pre_intersection']),'eff',round(sweep['max_ratio'],2),'sync',round(near['sync_m'] or -.001,5),okay,flush=True)
        write_csv(dest/'trials.csv',rows)
        write(dest/'details.json',book)
    write(dest/'summary.json',dict(total=len(rows),links=m.names,pairs=len(m.pa),passing={a:sum(r['both_within10'] for r in rows if r['asset']==a) for a in m.obj},scope='51 configurations from stowed to the candidate, 180 mm backoff. At fixed posture, move the base along x in 1 mm steps in geometry only. Both link4 tips must be first within 10 mm and other links must lag by more than 5 mm. 39 link meshes only if present. Excludes close neighbours, intra-hand, head cluster. No wheel meshes, scene, continuous collision or dynamics proof.'))
if __name__=='__main__':review(*map(Path,sys.argv[1:]))
