"""Obtain a verified subset of the released code without modifying the shared checkout."""
from pathlib import Path
import os,sys,json,hashlib,shutil
from v1_release import ROOT,R,read,sha,emit
from v1_branch import blob
SNAP=ROOT/'env/snapshot_basket.json'
C='208f92aa432907ab32cd76f78c6e613d5dbe96f4'
BK=ROOT/'src/basket_v1'
B=BK/'research/benchmarks/interactive_nav_v02'
D=B/'g2_navigation'
V=Path('/data20t/embodied/zkj/grscenes-benchmark-v1-test-basket-woven-20261221/runtime')
MAN=B/'basket_test/manifest.json'
def verify(copy=False):
    assert __debug__ and os.stat('/tmp').st_dev==ROOT.stat().st_dev!=os.stat('/').st_dev
    meta=read(SNAP);shared=Path(meta['official_source'])
    assert shared==Path('/data20t/embodied/zkj/grscenes-interaction-benchmark-v1-test-20261221')
    assert meta['commit']==meta['branches'][meta['branch']]==C and len(meta['branches'])==14
    assert meta['comparison']['ahead_by']==1 and meta['comparison']['behind_by']==0 and len(meta['comparison']['files'])==26
    assert len(meta['files'])==44 and Path(meta['runtime'])==V
    if copy:
        mismatch=[]
        for key,sig in meta['files'].items():
            file=shared/key
            if not file.resolve().is_relative_to(shared) or not file.is_file() or file.is_symlink() or blob(file)!=sig:mismatch.append(key)
        print('CHECKED',len(meta['files']),'vs GitHub, mismatches',len(mismatch),[Path(k).name for k in mismatch][:10],flush=True)
        assert not mismatch
        for key,sig in meta['files'].items():
            out=BK/key
            assert out.resolve().is_relative_to(BK)
            if not out.exists():
                out.parent.mkdir(parents=True,exist_ok=True)
                with (shared/key).open('rb') as src,out.open('xb')as dst:shutil.copyfileobj(src,dst)
    for key,sig in meta['files'].items():
        out=BK/key
        assert out.resolve().is_relative_to(BK) and not out.is_symlink()and blob(out)==sig,key
    assert all(str(p.relative_to(BK))in meta['files']for p in BK.rglob('*.py'))
    assert meta['upstream_manifest']==read(MAN)['manifest_sha256']
    return meta
if __name__=='__main__':verify(sys.argv[1:] == ['capture'])
