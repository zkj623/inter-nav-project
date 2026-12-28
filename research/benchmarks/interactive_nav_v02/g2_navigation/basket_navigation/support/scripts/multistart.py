"""Check for misregistered CAD with the original 22k points and fixed limits.
Additional starts perturb the measured camera ray and its cross direction.
No labels or navigation references. Keep an uncertain fit on hold.
"""
from pathlib import Path
import os,sys,math,copy
import numpy as np
from functools import lru_cache
from local_cut import ROOT,R,LIB,read,save,sha,decide
from local_scan import bind
from perception import foreground,templates,near_sample,robust_cost,rotation
from sixd import refine
from range_fine import verify,read_cam
from pose_eval import write_csv
def bank():return templates(LIB,Path(os.environ['BENCH'])/'fixtures/object_catalog.json')
def probes(files,cam):
    frames={}
    @lru_cache(1)
    def dense(i):return cam(files[i],1)
    frames['full']=dense
    return frames
def eligible(m):
    return bool(m['views']>=2 and m['fit_m']<.012 and m['size_error_m']<.12 and m['margin_m'] is not None and m['margin_m']>.01)
def study(cluster,m,shape,files,cams,cam):
    assert eligible(m)
    for j in cluster['frames']:
        if j not in cams:cams[j]=cam(files[j])
    _,tree,_=shape
    x0=np.asarray(m['xyz']).copy()
    eye=np.mean([cams[j][0][:2] for j in cluster['frames']],axis=0)
    delta=x0[:2]-eye;delta/=max(np.linalg.norm(delta),.01)
    axis=np.r_[delta,0.];side=np.r_[-delta[1],delta[0],0.]
    offsets=[(0,0),(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1),(2,0),(-2,0)]
    seeds=[(x0+.035*(i*axis+j*side),m['yaw']) for i,j in offsets]
    for y in (m['yaw']+13.,m['yaw']-13.,m['yaw']+180.,*m['other_yaws_deg']):seeds.append((x0,y))
    pts=near_sample(cluster['points'],1700)
    rows=[]
    for i,(initial,a) in enumerate(seeds):
        p=refine(cluster['points'],m['asset'],dict(yaw=float(a),xyz=initial),iterations=26)['primary']
        x=np.asarray(p['xyz_m']);yaw=p['rpy_deg'][2]%360.
        distance=tree.query((pts-x)@rotation(yaw),distance_upper_bound=.05)[0]
        cost=robust_cost(distance)
        verdict=verify(cluster,m['asset'],p['T_world_object'],cams)
        valid=bool(cost<.006 and p['normal_world'][2]>math.cos(math.radians(10)) and p['support']>=.85 and verdict['consistent'])
        rows.append(dict(index=i,seed_xyz=initial,seed_yaw=a,xy=x[:2],upright_fit_m=float(cost),primary=p,check=verdict,accepted=valid))
    passed=[v for v in rows if v['accepted']]
    ordered=sorted(passed or rows,key=lambda v:(v['check']['violation_fraction']+1-v['check']['coverage'],v['upright_fit_m']))
    best=ordered[0]
    spread=max([float(np.linalg.norm(np.subtract(v['xy'],best['xy']))) for v in passed] or [0.])
    nstarts=sum(np.linalg.norm(v['seed_xyz']-best['seed_xyz'])>=.03 for v in passed)
    adopted=bool(len(passed)>=2 and nstarts>=1 and spread<.012)
    return dict(asset=m['asset'],starts=len(seeds),baseline_fit_m=m['fit_m'],eligible=len(passed),distinct=nstarts,extent_m=spread,winner=best['index'],adopt=adopted,rows=rows)
def update(cluster,j,g,h,c,r):
    if not r['adopt']:return
    w=r['rows'][r['winner']];p=w['primary'];a=p['rpy_deg'][2]%360.
    assert w['accepted'] and w['check']['consistent'] and w['upright_fit_m']<.006
    obs=g['multi']
    alts=[]
    for z in r['rows']:
        if not z['accepted']:continue
        b=z['primary']['rpy_deg'][2]%360.
        if min([abs((t-b+180)%360-180) for t in [a]+[q['primary']['rpy_deg'][2] for q in alts]])>=5:
            alts.append(z)
    before=copy.deepcopy(obs)
    obs.update(xyz=p['xyz_m'],xy=p['xyz_m'][:2],yaw=a,fit_m=w['upright_fit_m'],other_yaws_deg=[z['primary']['rpy_deg'][2]%360 for z in alts],recovery=dict(initial=before,winning_start=r['winner'],valid_starts=r['eligible']))
    obs['rank_score_m']=obs['fit_m']+.055*obs['size_error_m']
    obs['margin_m']=before['margin_m']+before['rank_score_m']-obs['rank_score_m']
    g['accepted']=True
    h.update(accepted=True,primary=p,alternatives=[z['primary'] for z in alts])
    c.update(accepted=True,checks=[w['check']]+[z['check'] for z in alts],best=0,recovered=True)
def transfer(src,dst,models,task,cam):
    from fuse import compose
    from local_mission import one
    sid=task[:3];name=task+'.json'
    frames=src/'frames'/task;meta=read(src/'cuts'/name)['frames']
    for k,v in meta['inputs'].items():
        f=frames/k;assert sha(f)==v
        bind(f,dst/'frames'/task/k)
    bind(frames/'complete.json',dst/'frames'/task/'complete.json')
    bind(src/'index'/(sid+'.json'),dst/'index'/(sid+'.json'))
    files=sorted(frames.glob('v??.npz'));cams=probes(files,cam)
    groups=foreground(frames,ROOT/'env/priors'/(sid+'.npz'))
    g,h,c=[read(src/k/name) for k in ('geo','sixd','range')]
    results={}
    for j,(p,q,v,cl) in enumerate(zip(g,h,c,groups,strict=True)):
        m=p['multi'];assert m['point_count']==len(cl['points'])
        if v['accepted'] or not eligible(m):continue
        r=study(cl,m,models[m['asset']],files,cams,cam)
        update(cl,j,p,q,v,r)
        results[str(j)]=r
        w=r['rows'][r['winner']]
        print('REPEAT',src.name,m['asset'],r['eligible'],r['adopt'],w['upright_fit_m'],w['check']['coverage'],w['check']['violation_fraction'],flush=True)
    save(dst/'starts.json',results)
    for k,z in zip(('geo','sixd','range'),(g,h,c)):save(dst/k/name,z)
    for k in ['dino','clip','foreground']:bind(src/k/name,dst/k/name)
    compose(dst/'geo',dst/'dino',dst/'clip',dst/'sixd',dst/'fusion',[task])
    cut=decide(task,read(dst/'fusion'/name),read(dst/'foreground'/name)['pred'],meta)
    save(dst/'cuts'/name,cut)
    d=one(dst,task,dst/'review')
    save(dst/'summary.json',dict(source=str(src.relative_to(R)),input_sha256=sha(src/'cuts'/name),algorithm=sha(Path(__file__)),trials=sha(dst/'starts.json'),decision=d))
    print('PROPOSAL',dst.name,d['status'],d['missing'],d['selected'],flush=True)
if __name__=='__main__':
    from far_scan import configure,camera
    configure()
    dst=Path(sys.argv[1]).resolve();assert dst.parent==R
    dst.mkdir();models=bank()
    selected={}
    for key in sys.argv[2:]:
        src=R/('looktest01' if key in ['first','latest','both'] else 'lookextra01')/key
        transfer(src,dst/key,models,'S05-T02',camera)
        selected[key]=sha(dst/key/'summary.json')
    save(dst/'complete.json',dict(subsets=list(selected),points=22000,hashes=selected))
