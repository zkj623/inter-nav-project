"""Check answers after inference and admit only geometry-selected navigation."""
from prepare import *
from collections import Counter

def main():
    assert __debug__
    sp.run(['sha256sum','--quiet','--check',D/'lock.sha256'],check=True)
    assert sha(V/'SHA256SUMS')=='fcd9e43e4ee19ae578de79d80106047a08c83c8536eb32a9676374857f8722bd'
    nav=navigator()
    assert sha(N/'audit_g2_navigation.py')=='4a5a66361c0b4abdac3f70e4a95ae39efa654d7c3dbe34cd76e00f161bbaa1c4'
    base=R/'results/bkexp_n0109'
    assert sha(base/'robot.usdc')=='dd25050bc7c57fc34002889dd419b43dd26a5302f2246d3a66bf121c80af6076'
    assert sha(base/'standby_preparation_config.json')==sha(N/'standby_preparation_config.json')
    counts=Counter()
    jobs=[]
    for s in sorted(nav.RUNTIME.glob('S[0-9][0-9]')):
        for task in read(s/'episodes.json')['tasks']:
            t=task['id']
            f=D/'ready'/(t+'.json')
            row=read(f)
            assert row['task']==row['request']['id']==t
            assert all(task[k]==v for k,v in row['request'].items())
            assert row['obs']==sha(R/'results/capturer02'/s.name/'tracks.json')
            mode=row['mode']
            assert mode==choose({'sets':row},row['stages'])
            assert (mode=='navigate')==(task['class']=='no_interaction_optimal'),t
            counts[mode]+=1
            if mode=='navigate':
                assert row['policy']=='nav10' and row['scene']==sha(s/'physics_only.usdc')
                jobs.append(dict(task=t,mode=mode,input=sha(f)))
            else:
                b=A/'multi/r02'/t
                assert row['policy']=='r02' and mode=='interact'
                old=read(R/'general/run-r02'/(t+'.json'))
                assert old['decision']==sha(b/'decision.json') and old['depth']==row['obs']
                if row.get('no_plan'):
                    assert not (b/'summary.json').exists()
                    counts['no_plan']+=1
                else:assert row['summary']==sha(b/'summary.json')
    assert counts['navigate']==20 and counts['interact']==80 and len({j['task'] for j in jobs})==20
    meta=dict(r02=sha(V/'SHA256SUMS'),adapter=sha(D/'lock.sha256'),counts=dict(counts),jobs=jobs)
    path=D/'batch.json'
    if path.exists():assert read(path)==meta
    else:save(path,meta)
    print('READY',dict(counts),sha(path))
if __name__=='__main__':main()
