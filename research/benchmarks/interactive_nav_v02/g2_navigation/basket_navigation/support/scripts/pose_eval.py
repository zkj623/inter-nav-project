"""Evaluate scans only after inference. Oracle nearest association here is for scoring only."""
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import sys,os,json,csv
import numpy as np
from perception import rotation,coarse_group,templates

def iou(a,b):
    def area(v):return float(max(v[2]-v[0],0)*max(v[3]-v[1],0))
    i=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    return i/max(1,area(a)+area(b)-i)
def group_for_token(label):
    label=label.lower()
    for k,v in [('chair','chair'),('stool','stool'),('bin','bin'),('trash','bin'),('table','table'),('box','box'),('suitcase','case'),('basket','basket')]:
        if k in label:return v
    return 'unknown'

def vote(obj,predictions):
    votes={}
    for key,obs in obj['views'].items():
        best={}
        for d in predictions.get(key,{}).get('predictions',[]):
            ov=iou(obs['box'],d['box'])
            if ov<.35:continue
            group=group_for_token(d['label'])
            best[group]=max(best.get(group,0),d['score']*ov)
        for g,w in best.items():votes[g]=votes.get(g,0)+w
    return (max(votes,key=votes.get),votes) if votes else ('unknown',{})
def write_csv(outfile,rows):
    if not rows:return
    with outfile.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def periodic(a,b,mod):
    return abs((a-b+mod/2)%mod-mod/2)
def report(rows):
    ok=[r for r in rows if r['matched']]
    out={'total':len(rows),'matched':len(ok),'accepted':sum(r.get('accepted',0) for r in rows)}
    if not ok:return out
    for k in ['single_group','single_asset','fit_group','fit_asset','multi_group','multi_asset','dino_group','extent_asset','fused_group']:
        out[k+'_correct']=sum(r.get(k)==r['gt_'+k.split('_')[-1]] for r in ok)
    for k in ['single_xy_mm','fit_xy_mm','multi_xy_mm','single_axis_deg','fit_axis_deg','multi_axis_deg','yaw_raw_deg','multi_z_mm','adds_mm']:
        values=[r[k] for r in ok if r.get(k) is not None]
        if values:out[k]=dict(n=len(values),median=float(np.median(values)),p90=float(np.percentile(values,90)),max=float(max(values)),mean=float(np.mean(values)))
    out['raw_over_90']=sum(r['yaw_raw_deg']>90 for r in ok)
    out['raw_over_90_flagged']=sum(r['yaw_raw_deg']>90 and r['yaw_ambiguous'] for r in ok)
    out['ambiguous']=sum(r['yaw_ambiguous'] for r in ok)
    out['dino_unknown']=sum(r['dino_group']=='unknown' for r in ok)
    out['dino_disagrees']=sum(r['dino_group']!='unknown' and r['dino_group']!=r['multi_group'] for r in ok)
    return out
def audit(infer,dino,out):
    out.mkdir(parents=True,exist_ok=False)
    fixed=Path(os.environ['BENCH'])/'fixtures'
    bank=templates(Path(os.environ['G2_MODEL_ROOT'])/'object_assets',fixed/'object_catalog.json')
    rows=[];counts=[]
    for f in sorted(infer.glob('S??.json')):
        sid=f.stem
        gt=json.loads((fixed/sid/'episodes.json').read_text())['objects']
        detects=json.loads(f.read_text())
        preds=json.loads((dino/f.name).read_text()) if (dino/f.name).exists() else {}
        a=[o['position_m'][:2] for o in gt]
        b=[d['multi']['xy'] for d in detects]
        match={}
        if b:
            cost=cdist(a,b);ii,jj=linear_sum_assignment(cost)
            match={i:j for i,j in zip(ii,jj) if cost[i,j]<=.2}
        counts.append(dict(scene=sid,gt=len(gt),proposals=len(b),matched=len(match),accepted=sum(int(q['accepted']) for q in detects),accepted_matched=sum(int(detects[j]['accepted']) for j in match.values())))
        for i,o in enumerate(gt):
            asset=o['asset_id'];xy=o['position_m'][:2];yaw=o['yaw_deg']
            row=dict(scene=sid,instance=o['instance_id'],gt_asset=asset,gt_group=coarse_group(asset),gt_x=xy[0],gt_y=xy[1],gt_yaw=yaw,matched=int(i in match))
            rows.append(row)
            if i not in match: continue
            q=detects[match[i]];s=q['single'];m=q['multi']
            token,votes=vote(q,preds)
            # Only trust visual vocabulary as fallback if geometry was rejected.
            fused=m['group'] if q['accepted'] else token
            long_axis=yaw+90*int(o['dimensions_m'][1]>o['dimensions_m'][0])
            obs_long=m['yaw']+90*int(bank[m['asset']][2][1]>bank[m['asset']][2][0])
            directional=max(o['dimensions_m'][:2])/min(o['dimensions_m'][:2])>1.05
            if 'single_fit' in q:
                f1=q['single_fit'];dims=bank[f1['asset']][2]
                faxis=f1['yaw']+90*int(dims[1]>dims[0])
                row.update(fit_asset=f1['asset'],fit_group=f1['group'],fit_xy_mm=float(np.linalg.norm(np.array(xy)-f1['xy'])*1000),fit_axis_deg=periodic(faxis,long_axis,180) if directional else None)
            adds=None
            if m['asset']==asset:
                shape=bank[asset][0][::3]
                ref=shape@rotation(yaw).T+np.array(o['position_m'])
                val=shape@rotation(m['yaw']).T+np.array(m['xyz'])
                adds=float(cKDTree(ref).query(val)[0].mean()*1000)
            row.update(single_group=s['group'],single_asset=s['asset'],multi_group=m['group'],multi_asset=m['asset'],extent_asset=m['shape_only'],dino_group=token,fused_group=fused,dino_votes=json.dumps(votes),accepted=int(q['accepted']),views=m['views'],fit_mm=1000*m['fit_m'],single_xy_mm=float(np.linalg.norm(np.array(xy)-s['xy'])*1000),multi_xy_mm=float(np.linalg.norm(np.array(xy)-m['xy'])*1000),multi_z_mm=abs(m['xyz'][2]-o['position_m'][2])*1000,single_axis_deg=periodic(s['box_yaw'],long_axis,180) if directional else None,multi_axis_deg=periodic(obs_long,long_axis,180) if directional else None,yaw_raw_deg=periodic(m['yaw'],yaw,360),adds_mm=adds,yaw_ambiguous=int(len(m['other_yaws_deg'])>0),pred_x=m['xy'][0],pred_y=m['xy'][1],pred_yaw=m['yaw'])
    stats={key:report([r for r in rows if r['scene'] in scenes]) for key,scenes in [('all',['S%02d'%k for k in range(1,11)]),('development',['S%02d'%k for k in range(1,6)]),('second_layouts',['S%02d'%k for k in range(6,11)])]}
    stats['counts']=counts
    stats['detections']={k:sum(r[k] for r in counts) for k in ['gt','proposals','matched','accepted','accepted_matched']}
    stats['protocol']='0.2m one-to-one evaluation match, xy conditional on matches. Long-axis errors only for horizontal aspect ratio >1.05, mod 180 deg. ADD-S sampled on correctly identified CAD assets only. RGB support uses intersection over union >=.35 with projected depth clusters.'
    write_csv(out/'pose.csv',rows)
    (out/'scores.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats['all'],indent=2))
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
