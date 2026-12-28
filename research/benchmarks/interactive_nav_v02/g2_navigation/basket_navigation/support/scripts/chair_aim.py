"""Constrained high-back contact probe preparation for the two chair meshes.
No grasp inference. No physical command or permission for a robot.
"""
from contact_ik import *
def poses(x,m):
    return np.array([x.get(n,0.) for n in m.keys])
def folded():
    return json.loads((ROOT/'results/runtime_stool01/pose.json').read_text())
class Aim(Probe):
    def __init__(self,m,target,shift,fore,lateral,home):
        self.sign=lateral;self.minimum=fore;self.home=home
        super().__init__(m,target,shift)
    def calc(self,x):
        if self.last is not None and np.array_equal(x,self.last):return
        super().calc(x)
        w=self.out['wrist_frame']
        axis=self.out['axes']
        F=w[:,:,0];Y=w[:,:,2]
        DF=np.cross(axis[None,:,:],F[:,None,:])*self.model.active[:,:,None]
        DY=np.cross(axis[None,:,:],Y[:,None,:])*self.model.active[:,:,None]
        sig=self.sign*np.array([1.,-1.])
        g=np.r_[F[:,0]-self.minimum,.13-F[:,1],.13+F[:,1],sig*Y[:,1]-.885]
        D=np.vstack([DF[:,:,0],-DF[:,:,1],DF[:,:,1],sig[:,None]*DY[:,:,1]])
        self.g=np.r_[self.g,g]
        self.dg=np.vstack([self.dg,np.pad(D,((0,0),(0,2)))])
        self.value+=.000018*np.sum((x[:19]-self.home)**2)+.0005*np.sum(x[:5]**2)
        self.gradient[:19]+=.000036*(x[:19]-self.home)
        self.gradient[:5]+=.001*x[:5]
def run(out,n=9):
    out.mkdir();m=K()
    seed=508142;rng=np.random.default_rng(seed);home=poses(folded(),m)
    rows=[];records={}
    for a,variant,A,dist,T in targets():
        if variant!='upper_surface':continue
        record=dict(asset=a,rot=T,contacts=A,standoff=dist,candidates=[],scope='Kinematic upper-back two-hand contact probe. Both forearm tools face toward the asset. Opposing fingers are roughly horizontal. Requires mesh, motion, scene and dynamics screening before interpretation. No authorization.',physical_execution_authorized=False)
        baseline=json.loads((ROOT/('results/ik01/'+a+'_upper_surface_static.json')).read_text())
        assert np.allclose(A,baseline['contacts'])
        for sign in [1,-1]:
            for j in range(n):
                x=next(seeds(1,seed));x[-2]=dist+.05
                if j%3==0:
                    x[:19]=home
                    x[0:3]=[-.09,.24,-.04]
                    x[5:12]=[1.52,1.50,.85,-.27,-.7,-.70,-.18]
                    x[12:19]=[-1.52,1.50,-.85,-.27,.7,-.70,.18]
                elif j%3==1:
                    x[:19]=poses(baseline['attempts'][j%len(baseline['attempts'])]['pose'],m)
                if j>1:x[:19]+=rng.normal(0.,[.05]*5+[.40]*14)
                prev=None
                for c,lim in enumerate([.90,.73,.55]):
                    solver=Aim(m,A,dist,lim,sign,home)
                    r=solver.run(x)
                    y=poses(r['pose'],m)
                    values=m.evaluate(y)
                    frame=values['wrist_frame']
                    r.update(id=len(record['candidates']),initial=j,sign=sign,lower_forward=lim,forward=frame[:,:,0],closing=frame[:,:,2],label=a)
                    record['candidates'].append(r)
                    rows.append(dict(asset=a,trial=r['id'],initial=j,sign=sign,forward_min=lim,converged=int(r['converged']),bounds=int(r['feasible']),position=int(r['within25']),pass_static=int(r['static_within25']),max_error_mm=r['max_error_mm'],body_peak=r['static_empty']['maximum_static_effort_fraction'],with_mass=r['static_loaded']['maximum_static_effort_fraction'],joint_distance=np.linalg.norm(y-home)))
                    if not r['feasible']:continue
                    x=np.r_[y,r['object_shift'][:2]]
                    if r['static_within25'] and r['max_error_mm']<3:break
            sub=[x for x in rows if x['asset']==a and x['sign']==sign]
            print(a,sign,'trials',len(sub),'bounded',sum(x['bounds'] for x in sub),'static',sum(x['pass_static'] for x in sub),'best_mm',min([x['max_error_mm'] for x in sub if x['bounds']] or [None]),flush=True)
        write(out/(a+'.json'),record)
        write_csv(out/'solutions.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 9)
