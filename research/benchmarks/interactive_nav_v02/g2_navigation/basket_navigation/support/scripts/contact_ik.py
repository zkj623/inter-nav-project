"""Review of alternate paired contact locations. Point IK is an optimistic test.
All lengths in metres, base horizontal with origin 0.04 m above level floor.
No motion, grip, object manipulation, or hardware command is generated.
"""
import os,sys,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from tip_bound import meshes,GravityCompensation,anchors,catalog
from staging import LIB
from pose_eval import write_csv
from perception import rotation
ROOT=Path(os.environ['ROOT'])
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else x.item()))
def fingertips(g):
    parts=meshes()
    FK=g.k.fk({'idx31_gripper_l_inner_joint1':-.2,'idx71_gripper_r_inner_joint1':-.2})
    centers=[]
    for side in 'lr':
        tips=[]
        for pad in ('inner','outer'):
            key='gripper_'+side+'_'+pad+'_link4'
            V,_=parts[key]
            T=np.linalg.inv(FK['arm_'+side+'_link7'])@FK[key]
            points=V@T[:3,:3].T+T[:3,3]
            tips.append(points[points[:,0]>points[:,0].max()-.01].mean(0))
        centers.append(np.mean(tips,axis=0))
    return np.asarray(centers)
class K:
    def __init__(self):
        self.g=g=GravityCompensation();self.tcp=fingertips(g)
        self.js=g.js;self.keys=[j['name'] for j in g.js]
        self.limits=np.array([j['effort'] for j in self.js])
        self.low=np.array([j['lower'] for j in self.js]);self.high=np.array([j['upper'] for j in self.js])
        self.low[:5]=np.maximum(self.low[:5],-np.radians(35))
        self.high[:5]=np.minimum(self.high[:5],np.radians(35))
        self.ends=['arm_l_link7','arm_r_link7']
        self.active=np.array([[n in g.e.desc[j['name']] for j in g.js] for n in self.ends])
        self.upper=np.array([[k['child'] in g.e.desc[j['name']] for k in g.js] for j in g.js])
        self.moving=(g.mask.sum(axis=0)>0)
        self.mask=g.mask[:,self.moving];self.centers=g.points[self.moving]
        self.masses=g.masses[self.moving];self.links=[l for l,ok in zip(g.links,self.moving) if ok]
        self.name=[j['child'] for j in self.js];self.axes=np.stack([j['axis'] for j in self.js])
        assert len(self.js)==19 and np.allclose(g.e.upright,np.eye(3))
    def coords(self,x):
        return dict(idx31_gripper_l_inner_joint1=-.2,idx71_gripper_r_inner_joint1=-.2,**dict(zip(self.keys,x[:19])))
    def evaluate(self,x):
        g=self.g;q=self.coords(x);fk=g.k.fk(q)
        U=np.stack([fk[n] for n in self.name])
        origins=U[:,:3,3];axes=(U[:,:3,:3]@self.axes[:,:,None])[:,:,0]
        W=np.stack([fk[n] for n in self.ends])
        hand=(W[:,:3,:3]@self.tcp[:,:,None])[:,:,0]+W[:,:3,3]
        H=np.cross(axes[None,:,:],hand[:,None,:]-origins[None,:,:])*self.active[:,:,None]
        joint_positions=np.stack([fk[n] for n in self.links])
        center=(joint_positions@self.centers[:,:,None])[:,:3,0]
        mass_moment=self.mask@(center*self.masses[:,None])-origins*g.groupmass[:,None]
        axis=fk['body_link5'][:3,2]
        axisjac=np.zeros(19);axisjac[:5]=np.cross(axes[:5],axis)[:,2]
        moments=9.81*np.cross(axes,mass_moment)
        reaction=.5*(H[0]+H[1])*9.81
        # Differentiated potential energy. For ancestor i of j, the mixed
        # derivative uses a_i cross (a_j cross (p-o_j)), summed by subtree.
        def hessian(v):
            z=(np.outer(axes[:,0],v[:,1])-np.outer(axes[:,1],v[:,0]))*self.upper
            return z+np.triu(z,1).T
        assert np.all(~np.tril(self.upper,-1))
        return dict(wrist_frame=W[:,:3,:3],axes=axes,point=hand+[0,0,.04],jac=H.transpose(0,2,1),tilt=axis[2],dtilt=axisjac,tau=moments[:,2],dtau=hessian(moments),load=(moments+reaction)[:,2],dload=hessian(moments+reaction))
    def check(self):
        rng=np.random.default_rng(50957)
        peak=np.zeros(5)
        for k in range(6):
            x=rng.uniform(self.low,self.high)
            d=self.evaluate(x);q=self.coords(x)
            a=self.g.e.check(q);b=self.g.e.check(q,[(u,.5,v) for u,v in zip(self.ends,self.tcp)])
            peak[0]=max(peak[0],abs(np.max(abs(d['tau'])/self.limits)-a['maximum_static_effort_fraction']),abs(np.max(abs(d['load'])/self.limits)-b['maximum_static_effort_fraction']))
            for j,h in enumerate(np.eye(19)*1e-6):
                plus=self.evaluate(x+h);minus=self.evaluate(x-h)
                for i,(name,grad) in enumerate([('point','jac'),('tilt','dtilt'),('tau','dtau'),('load','dload')]):
                    peak[i+1]=max(peak[i+1],np.max(abs((plus[name]-minus[name])/2e-6-d[grad][...,j])))
        if peak.max()>1e-5:raise ArithmeticError(peak)
        return dict(poses=6,all_joints=19,step_rad=1e-6,max_abs_error=dict(zip(['upstream_peak_fraction','tcp_position_jacobian','vertical_axis_derivative','gravity_jacobian','gravity_payload_jacobian'],peak)))
class Probe:
    def __init__(self,model,target,standoff,effort=True,loaded=True):
        self.model=model;self.target=target;self.d=standoff;self.effort=effort;self.loaded=loaded;self.last=None
    def calc(self,x):
        if self.last is not None and np.array_equal(self.last,x):return
        self.last=x.copy()
        model=self.model;d=model.evaluate(x)
        self.out=d
        error=d['point']-self.target-[*x[19:21],0.]
        J=np.concatenate([d['jac'],np.broadcast_to(-np.eye(3)[:,:2],(2,3,2))],axis=2)
        self.error=error
        self.value=float(10*np.sum(error**2)+1e-7*(x@x))
        self.gradient=20*np.einsum('tij,ti->j',J,error)+2e-7*x
        g=[[d['tilt']-np.cos(np.radians(19.99))]];D=[d['dtilt'][None,:]]
        for method in (('tau','load') if self.loaded else ('tau',)) if self.effort else ():
            for sign in [-1.,1.]:
                g.append(.799+sign*d[method]/model.limits);D.append(sign*d['d'+method]/model.limits[:,None])
        self.g=np.concatenate(g);self.dg=np.pad(np.vstack(D),((0,0),(0,2)))
    def objective(self,x):self.calc(x);return self.value,self.gradient
    def constraints(self,x):self.calc(x);return self.g
    def jacobian(self,x):self.calc(x);return self.dg
    def run(self,seed):
        m=self.model
        lower=np.r_[m.low,self.d,-.16];upper=np.r_[m.high,1.075,.16]
        r=minimize(self.objective,np.clip(seed,lower,upper),jac=True,method='SLSQP',bounds=list(zip(lower,upper)),constraints=dict(type='ineq',fun=self.constraints,jac=self.jacobian),options=dict(maxiter=110,ftol=2e-9))
        x=r.x;self.calc(x);q=m.coords(x);g=m.g
        base=g.e.check(q);load=g.e.check(q,[(u,.5,v) for u,v in zip(m.ends,m.tcp)])
        assert abs(base['maximum_static_effort_fraction']-np.max(abs(self.out['tau'])/m.limits))<1e-8
        assert abs(load['maximum_static_effort_fraction']-np.max(abs(self.out['load'])/m.limits))<1e-8
        errs=np.linalg.norm(self.error,axis=1)
        bounded=bool((x>=lower-1e-7).all() and (x<=upper+1e-7).all() and self.g.min()>=-2e-5)
        accepted=bool(bounded and base['ok'] and load['ok'] and max(errs)<=.025)
        return dict(converged=bool(r.success),n_iter=r.nit,reason=r.message,feasible=bounded,within25=bool(bounded and max(errs)<=.025),static_within25=accepted,max_error_mm=float(max(errs)*1000),errors_mm=errs*1000,point_m=self.out['point'],object_shift=[*x[19:],0.],pose=q,static_empty=base,static_loaded=load)

def seeds(N,s):
    rng=np.random.default_rng(s)
    for i in range(N):
        x=np.zeros(21)
        x[:5]=[-.145,.255,.055,0.,0.]
        x[5:12]=[-1.65,-1.52,0.,-.19,0.,-.125,0.]
        x[12:19]=[1.65,-1.52,0.,-.19,0.,-.125,0.]
        if i:
            x[:5]+=rng.normal(0,[.15,.18,.12,.08,.18])
            for j,sign in [(5,1),(12,-1)]:
                if i%3==0:
                    x[j:j+7]=[1.15*sign,1.61,.18*sign,.3,.1*sign,-.15,.3*sign]
                x[j:j+7]+=rng.normal(0,[.35,.29,.75,.33,.68,.22,.54])
        x[-2:]=[.65,rng.uniform(-.05,.05)]
        yield x
def targets():
    # Catalog contact centers, with the documented display rotation restored.
    # An elevated reference with the *same* geometry checks the optimizer on
    # a positive example. It is not present in the original rooms.
    for a in ['stool_wood_four_leg','table_side','basket_woven','stool_rectangular','chair_dining','chair_wheeled']:
        with np.load(LIB/(a+'.npz')) as z:V=z['vertices'].astype(float)
        m=catalog()[a];T=rotation(m['display_yaw_deg'])
        ab=anchors(a)@T.T;P=V@T.T
        span=float(max(0,-np.min(P[:,0]))+.36)
        yield a,'catalog',ab,span,T
        if not a.startswith('chair'):
            yield a,'raised_control',ab+[0,0,.35],span,T
            continue
        # Alternate height. High-back surface points are exploratory contact
        # targets for an approach study only. No grasp direction is inferred.
        upper=V[V[:,2]>V[:,2].max()-.14]
        center=upper[:,:2].mean(axis=0)
        direction=center/max(1e-10,np.linalg.norm(center))
        if np.linalg.norm(direction)<.99:
            _,_,W=np.linalg.svd(upper[:,:2]-center,False)
            direction=W[-1,:]
        # Stand on the positive backrest side of the asset, looking inward.
        T=rotation(180.-np.degrees(np.arctan2(direction[1],direction[0])))
        A=upper@T.T;P=V@T.T;contact=[]
        scale=min(.175,.40*float(np.ptp(A[:,1])))
        for s in [1,-1]:
            pos=np.array([A[:,0].min(),np.mean(A[:,1])+s*scale,A[:,2].max()-.055])
            i=np.argmin(np.linalg.norm((A-pos)*[1.3,1.,1.],axis=1))
            contact.append(A[i])
        yield a,'upper_surface',np.array(contact),float(-P[:,0].min()+.36),T
def experiment(dest,n=8):
    dest.mkdir();m=K();check=m.check()
    print('Differentiation checked:',check,flush=True)
    report=dict(gradient_test=check,centers_at_link7=m.tcp,starts=n,seed=890211,goal='Minimize sum of squared errors of two TCP proxy locations. Coordinate frame is level base with floor z=0 and base z=0.04, object in the displayed orientation or two high surface vertices on the rear. Upright body-joint bound 35 degrees, torso tilt 19.99. Static target uses both empty and equal shares of 1 kg, <=79.9% URDF effort. Maximum proxy error 25 mm. Minimum x standoff is frontmost mesh extent + 0.36 m. No orientation, grip force, support, collision, or trajectory check. Elevated control adds 350 mm in z, not a benchmark observation. Failure to find a solution does not establish infeasibility.',authorization=False)
    rows=[];sweep=[]
    for a,variant,A,dist,T in targets():
        for mode in ['posture','static']:
            solver=Probe(m,A,dist,mode=='static')
            attempts=[solver.run(x) for x in seeds(n,report['seed'])]
            best=min(attempts,key=lambda r:(not r['feasible'],r['max_error_mm']))
            label=a+'_'+variant+'_'+mode
            spec=dict(asset=a,variant=variant,criterion=mode,rot=T,contacts=A,standoff=dist,best=best,attempts=attempts,authorization=False)
            write(dest/(label+'.json'),spec)
            row=dict(asset=a,variant=variant,mode=mode,standoff_m=dist,left_z_m=A[0,2],right_z_m=A[1,2],separation_m=np.linalg.norm(A[1]-A[0]),starts=n,solutions=sum(x['feasible'] for x in attempts),within25=sum(x['within25'] for x in attempts),static_within25=sum(x['static_within25'] for x in attempts),best_converged=int(best['converged']),best_bound_ok=int(best['feasible']),max_error_mm=best['max_error_mm'],tilt=best['static_empty']['torso_tilt_deg'],effort_empty=best['static_empty']['maximum_static_effort_fraction'],effort_loaded=best['static_loaded']['maximum_static_effort_fraction'],worst=best['static_loaded']['worst_joint']['joint'],base_x_m=best['object_shift'][0],base_y_m=best['object_shift'][1])
            rows.append(row)
            print(label,round(row['max_error_mm'],2),'mm',row['solutions'],row['within25'],row['static_within25'],flush=True)
            write_csv(dest/'points.csv',rows)
    report.update(rows=rows)
    write(dest/'summary.json',report)
if __name__=='__main__':experiment(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 8)
