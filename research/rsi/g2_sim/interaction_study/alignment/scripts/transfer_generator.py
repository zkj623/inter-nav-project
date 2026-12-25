"""Three additional planner-selected rooms. No changes to weights, illumination or timings."""
import ast
from dataset import *
D=L/'scripts'
def write(name,s):
    ast.parse(s)
    p=D/name
    if p.is_file():
        assert s==p.read_text()
    else:
        with p.open('x')as f:f.write(s)

ref=D/'room_runner3.py'
control=D/'open_runner.py'
original=sha(L/'results/room_s01t08_v2/meta.json')
assert sha(ref)==read(L/'results/scene0803/summary.json')['runner']
assert sha(control)==read(L/'results/s01open01/summary.json')['runner']
from transfer_text import per_room
for before,name in [(ref,'transfer_live.py'),(control,'transfer_open.py')]:
    s=before.read_text()
    s=per_room(s,original)
    write(name,s)
s=(D/'room_episode3.py').read_text().replace('room_runner3.py','transfer_live.py').replace('room_episode3.py','transfer_episode.py')
s=s.replace(sha(ref),sha(D/'transfer_live.py'))
s=s.replace("'"+original+"'","os.environ['OVERLAY_SHA']")
# The original builder matched the station launcher's list, not paired.py.
# Change only slot selection in the launcher. The physics runner hashes stay pinned.
selector = 'for i in [3,4,0,1,2]:'
assert s.count(selector) == 1
s=s.replace(selector, "for i in map(int,os.environ['G2_SLOTS'].split(',')):")
write('transfer_episode.py',s)
print('pinned',sha(D/'transfer_live.py'),sha(D/'transfer_open.py'))
