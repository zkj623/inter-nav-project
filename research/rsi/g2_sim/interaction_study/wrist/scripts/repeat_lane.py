"""Counterbalance the order of the two frozen pre-close wrist policies.
Paired repeats are separate from the first-scorable study, use the same run wrapper unchanged.
"""
from vcommon import *
from wrist_queue import test_one
import argparse,fcntl
def run(lane,slots):
    layout=read(V/'protocol/repeat_study.json')
    assert layout['queue']==sha(Path(__file__)) and layout['upstream']==sha(V/'scripts/wrist_queue.py')
    assert layout['cases']==sha(V/'protocol/repeat_cases.csv')
    with (V/'state'/('lane_'+lane+'.lock')).open('a')as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for r in rows(V/'protocol/repeat_cases.csv'):
            if r['lane']!=lane:continue
            mode=r['variant']+'_'+r['sign']
            cfg=V/'protocol'/(mode+'.json')
            assert sha(cfg)==r['config']
            original=read(V/'protocol'/(r['parent']+'_'+r['sign']+'.json'))
            assert dict(original,name=mode)==read(cfg)
            test_one(mode,r['task'],slots)
    print('FINISHED repeat',lane,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lane',choices=['a','b'],required=True)
    p.add_argument('--slots',required=True)
    a=p.parse_args();run(a.lane,list(map(int,a.slots.split(','))))
