"""Independent geometric review of anonymous tracks. Called only after planning.
The reference episode selects the scoring map, never a planning option.
"""
from pathlib import Path
import math,os
from collections import Counter
import numpy as np
from scipy import ndimage as nd
from v1_relay_check import P,cells,clear,footprint_clear,block,shape,line
from v1_release import R,ROOT,MODEL,read,sha
class Review:
    def __init__(self,e,obs,binding):
        self.obs=obs;self.env=e;self.keys=sorted(obs)
        sid=e.sid
        assert len(binding)==3 and len(set(binding.values()))==3
        self.true={k:e.obj[e.by_key[binding[k]]] for k in self.keys}
        with np.load(R/'v1geo01'/sid/'static.npz')as f:
            assert np.allclose(e.grid['origin'],f['origin'])
            self.hard=e.grid['blocked']|f['full']|f['low']
        self.origin=e.grid['origin'];self.shape=self.hard.shape
        margin=nd.distance_transform_edt(~self.hard)*P
        self.blind=margin<=.06;self.invalid=~e.grid['nominal']|(margin<=.36)
        self.proj={}
        for k in self.keys:
            a=self.obs[k];b=self.true[k]
            assert b['asset_id']==a['asset']=='basket_woven'
            ref=e.proj[b['asset_id'],b['yaw_deg']]['nominal']
            self.proj[k,'perceived']=shape(a['asset'],a['yaw'])
            self.proj[k,'actual']=shape(a['asset'],b['yaw_deg'],ref)
            self.proj[k,'band']=shape(a['asset'],b['yaw_deg'],ref,True)
    def cell(self,p):return np.rint((np.asarray(p)[:2]-self.origin)/P).astype(int)[::-1]
    def validate(self,plan,task,mode):
        assert plan['task']==task['id'] and not plan['physical_execution_authorized']
        assert np.allclose(self.origin,plan['origin'],rtol=0.,atol=1.e-7)and abs(plan['pitch_m']-P)<1e-7
        initial=task['start_cell'];goal=task['goal_cell']
        assert plan['start']==initial and plan['goal']==goal
        branch=plan['plan'];assert branch and not branch['authorized']
        assert sorted(v['key']for v in branch['stages'])in [sorted(a)for a in plan['sets']['guard']]
        errors=[];counts=Counter()
        predicted={k:self.cell(self.obs[k]['xy']) for k in self.keys}
        real={k:np.asarray(self.true[k]['cell']) for k in self.keys}
        loc=(predicted if mode=='perceived'else real).copy()
        landed=set();cursor=initial
        def masks(skip=None):
            bad=self.invalid.copy();blind=self.blind.copy();obs=self.hard.copy()
            for k,pt in loc.items():
                if k==skip:continue
                m='band' if mode=='band'and k in landed else 'actual'if mode=='band'else mode
                disk,hull=self.proj[k,m]
                block(bad,pt,disk);block(blind,pt,hull);block(obs,pt,hull)
            return bad,blind,obs
        def check(value,tag):
            counts[tag]+=1
            if not value:errors.append(tag)
        def verify_route(record,begin,last,forbidden,tag):
            points,length=cells(record['cells'],begin,last)
            assert abs(record['distance_m']-length)<1e-5
            check(clear(forbidden,points),tag)
            return length
        coupled=0.;distance=0.
        for r in branch['stages']:
            k=r['key'];d=np.asarray(r['offset_rc']);asset=self.true[k]['asset_id']
            assert not r['authorized'] and k not in landed and asset==r['asset']
            assert self.obs[k]['status'] in ('ordered_review','swap_only') and self.obs[k]['measurement']['seen']>=2 and self.obs[k]['measurement']['fit_mm']<6.
            assert np.array_equal(r['initial_cell'],predicted[k])
            assert .52<=np.linalg.norm(d)*P<=1.02
            assert np.allclose([math.sin(r['base_yaw_rad']),math.cos(r['base_yaw_rad'])],-d/np.linalg.norm(d))
            entry=r['entry'];guide=r['object'];path=np.asarray(guide['cells'])
            base=np.asarray(r['base_coupled_cells'])
            assert np.array_equal(base,path+d)
            pre=masks()[0];free,blind,obs=masks(k)
            distance+=verify_route(entry,cursor,base[0],pre,'entry')
            sweep,length=cells(path,predicted[k],r['landing_cell'])
            assert abs(length-guide['distance_m'])<1e-5
            motion=sweep+loc[k]-predicted[k]
            delta=d+predicted[k]-loc[k]
            m='actual' if mode=='band'else mode
            robot,hull=self.proj[k,m]
            check(clear(free,sweep+d),'base_guided')
            check(footprint_clear(obs,motion,hull),'object_guided')
            check(footprint_clear(blind,motion,line(delta)),'line_of_sight')
            check(not np.any((robot==delta).all(1)),'object_separation')
            cursor=base[-1];loc[k]=path[-1]+loc[k]-predicted[k];landed.add(k)
            if mode=='band':hull=self.proj[k,'band'][1]
            check(clear(obs,loc[k]+hull),'placement')
            check(not masks()[0][tuple(cursor)],'can_release')
            coupled+=length
        last=masks()[0]
        length=verify_route(branch['exit'],cursor,goal,last,'depart')
        check_final=verify_route(branch['after_from_start'],initial,goal,last,'reopened')
        assert abs(coupled-branch['coupled_m'])<1e-6 and abs(distance+coupled+length-branch['whole_base_m'])<1e-6
        return dict(ok=int(not errors),flags='|'.join(sorted(set(errors))),steps=sum(counts.values()))
