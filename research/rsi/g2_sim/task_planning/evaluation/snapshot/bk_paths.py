"""Export marker-free decisions. Keep the two search policies separate."""
from pathlib import Path
import os,sys,numpy as np
from v1_release import ROOT,R,MODEL,read,sha,emit,table
from v1_guard import load_geo
from bk_core import scene,Strategy
def unpack(src,which='first'):
    data=read(src/'summary.json');sid=data['scene']
    cfg=read(R/'bkinput01/summary.json');assert cfg['commit']==data['release']
    reqfile=R/'bkinput01/requests'/(sid+'.json')
    assert sha(reqfile)==cfg['requests'][sid]==data['request']
    req=read(reqfile)
    if which=='first':key=data['first']
    else:key=sid+'_%02d'%int(which)
    if not key:return req,None,None,None,None,None
    pose=src/(key+'.json');assert sha(pose)==data['measured'][key]
    obs=read(pose)
    if not obs['complete']:return req,None,None,None,None,None
    path=R/'release01/inputs'/(sid+'.npz')
    assert sha(path)==cfg['static'][sid]==req['inputs']
    mesh=MODEL/'object_assets/basket_woven.npz';assert sha(mesh)==cfg['mesh']
    with np.load(path) as f:fields={k:f[k]for k in f}
    extra=load_geo(sid,R/'v1geo01')
    walls=fields['blocked'] | extra['full'] | extra['low']
    assert extra['full'].shape==fields['blocked'].shape
    return req,obs,fields,walls,mesh,pose
def run(src,out,which='first'):
    assert src.parent==out.parent==R and __debug__ and not out.exists()
    req,obs,base,wall,mesh,pose=unpack(src,which)
    out.mkdir()
    rows=[];files={};sid=req['scene']
    for mode in ['nominal','robust']:
        if obs:finder=Strategy(scene(req,obs,base,mesh),wall,mesh,mode=='robust')
        for t in req['tasks']:
            k=t['id']
            if not obs:
                z=dict(task=k,sets={'optimistic':[],'nominal':[],'guard':[]},plan=None,diagnostic={'no_complete_observation':1},next_step='rescan',physical_execution_authorized=False)
            else:z=finder.solve_request(t)
            a=z['plan'];sets=z['sets']
            row=dict(scene=sid,task=k,mode=mode,frames=obs['frames']if obs else 0,selected='|'.join(sets['guard'][0])if sets['guard']else '',plan=int(bool(a)),moved='|'.join(v['key']for v in a['stages'])if a else '',loaded_m=a and a['coupled_m'],base_m=a and a['whole_base_m'],status=z['next_step'],**{h:len(v[0])if v else None for h,v in sets.items()})
            rows.append(row)
            name=mode+'/'+k+'.json';emit(out/name,z);files[name]=sha(out/name)
            print('PATH',sid,k,mode,row['selected'],row['plan'],row['moved'],row['status'],flush=True)
    table(out/'tasks.csv',rows)
    emit(out/'summary.json',dict(scene=sid,policy=which,source=src.name,source_hash=sha(src/'summary.json'),obs=sha(pose)if obs else None,frames=obs['frames']if obs else 0,decisions=files,rows=sha(out/'tasks.csv'),code=sha(Path(__file__)),engine=sha(ROOT/'scripts/bk_core.py'),guard=sha(ROOT/'scripts/v1_relay4.py'),physical_execution_authorized=False))
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),*sys.argv[3:])
