"""Perception from static geometry and calibrated depth frames only."""
import sys, os, numpy as np
from pathlib import Path
from v1_release import ROOT,R,sha,read,emit
from v1_guard import load_geo
from bk_source import B
import bk_instance as bi
import local_scan,multistart
from far_scan import camera
from long_depth import set_limit

def observe(src,background,n):
    from perception import foreground
    local_scan.foreground=lambda src,grid:foreground(src,grid,range(n))
    set_limit(6.)
    local_scan.read_cam=camera
    bank=multistart.bank()
    proposals,poses,reports=local_scan.geometry(src,background,bank)
    if any(not p['accepted'] and multistart.eligible(p['multi']) for p in proposals):
        files=sorted(src.glob('v??.npz'))[:n]
        cams=multistart.probes(files,camera)
        for j,(p,q,v,c) in enumerate(zip(proposals,poses,reports,local_scan.foreground(src,background),strict=True)):
            m=p['multi']
            if v['accepted'] or not multistart.eligible(m):continue
            refit=multistart.study(c,m,bank[m['asset']],files,cams,camera)
            multistart.update(c,j,p,q,v,refit)
    if sum(p['accepted'] and p['multi']['asset']==bi.ASSET for p in proposals)<3:
        import v1_partial,v1_completion
        files=sorted(src.glob('v??.npz'))[:n]
        cams=multistart.probes(files,camera)
        for j,(p,c) in enumerate(zip(proposals,local_scan.foreground(src,background),strict=True)):
            if not p['accepted'] and v1_partial.eligible(c):
                trial=v1_partial.investigate(c,bank,files,cams)
                print('partial',j,v1_completion.fit(dict(trial,cluster=j),proposals,poses,reports))
    anchors=np.stack([np.asarray(read(B/'basket_test/grasp_seed.json')['plan']['candidate'][k]['pose'])[:3,3]for k in ('left','right')])
    mesh=read(R/'symmetry01/summary.json')['geometry'][bi.ASSET]
    records={};cameras={}
    for j,(p,z,r) in enumerate(zip(proposals,poses,reports)):
        m=p['multi']
        print('candidate',m['asset'],round(1000*m['fit_m'],2),r['accepted'])
        if not r['accepted'] or m['asset']!=bi.ASSET:continue
        item=dict(index=j,asset=m['asset'],group=m['group'],xy=m['xy'],yaw=m['yaw'],alternatives=list(m['other_yaws_deg']),seen=len(p['views']),views=sorted(p['views']),sixd=z['primary'],sources=['template_fit','multiview_depth_validation'],fit_mm=1000.*m['fit_m'],points=m['point_count'],recovered=False)
        for name in item['views']:
            if name not in cameras:
                with np.load(src/(name+'.npz')) as q:cameras[name]={k:q[k]for k in q}
        key='B%02d'%(len(records)+1)
        tr=bi.pose(key,item,cameras,mesh,anchors)
        records[key]=tr
        print('track',key,tr['xy'],tr['headings'],tr['status'])
    return records

def survey(sid):
    # Dataset adapter. The policy sees no simulator actors or task annotations.
    src=Path('/data20t/embodied/zzx/inter-nav-g2-20261220/results')/('bkrgb'+sid+'b')/sid
    if not src.is_dir():src=ROOT/'agents/vision/captures'/sid
    dst=R/'capturer02'/sid
    cfg=read(R/'bkinput01/summary.json')
    assert sha(src/'survey.json')==cfg['sealed'][sid]
    files=sorted(src.glob('v??.npz'));assert len(files)==36
    dst.mkdir(parents=True,exist_ok=True)
    static=R/f'release01/inputs/{sid}.npz'
    assert sha(static)==cfg['static'][sid]
    with np.load(static) as a:
        np.savez_compressed(dst/'background.npz',blocked=a['blocked']|load_geo(sid,R/'v1geo01')['full'],origin=a['origin'],resolution=a['resolution'])
    for n in (36,24,12,18,30):
        tracks=observe(src,dst/'background.npz',n)
        if len(tracks)==3 and all(v['status']!='rescan' for v in tracks.values()):break
    ok=len(tracks)==3 and all(v['status']!='rescan' for v in tracks.values())
    emit(dst/'tracks.json',dict(scene=sid,tracks=tracks,complete=ok,frames=n,sensor={f.name:sha(f)for f in files[:n]},code=sha(Path(__file__)),static=sha(static),physical_execution_authorized=False))
    print('COMPLETE',ok)
if __name__=='__main__':survey(sys.argv[1])
