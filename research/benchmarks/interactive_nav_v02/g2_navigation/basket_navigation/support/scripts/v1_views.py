"""Freeze all 10 virtual camera station sequences using V1 static maps alone."""
from pathlib import Path
import numpy as np,sys,os,json,hashlib
ROOT=Path(os.environ['ROOT'])
PUBLIC=ROOT/'results/release01'
PLAN=ROOT/'results/v1stations'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    from survey import station_plan
    assert __debug__
    PLAN.mkdir()
    sealed={}
    for i in [7,2,5,10,3,1,9,8,4,6]:
        sid='S%02d'%i
        p=PUBLIC/'inputs'/(sid+'.npz')
        with np.load(p) as z:
            assert abs(float(z['resolution'])-.03)<1e-6
            assert set(z.files)=={'nominal','optimistic','origin','resolution','blocked','base_blocked','floor'}
        v=station_plan(p,36);assert v['input_sha256']==digest(p)
        v.update(scene=sid,rule='ordered prefix, static floor only, V1',generator=digest(ROOT/'scripts/survey.py'),physical_execution_authorized=False)
        dest=PLAN/(sid+'.json')
        dest.write_text(json.dumps(v,indent=2,allow_nan=False))
        sealed[sid]=digest(dest)
        print('SITES',sid,[(n,round(v['sites'][n-1]['static_grid_coverage'],3)) for n in (8,24,36)],flush=True)
    (PLAN/'sealed.json').write_text(json.dumps(sealed,indent=2))
def scans(scene,save):
    source=PLAN/(scene+'.json')
    assert digest(source)==json.loads((PLAN/'sealed.json').read_text())[scene]
    v=json.loads(source.read_text())
    assert v['scene']==scene and v['input_sha256']==digest(PUBLIC/'inputs'/(scene+'.npz'))
    (save/'survey.json').write_bytes(source.read_bytes())
    for k,q in enumerate(v['sites']):
        yield 'v%02d'%k,np.asarray(q['eye']),np.asarray(q['aim'])
if __name__=='__main__':run()
