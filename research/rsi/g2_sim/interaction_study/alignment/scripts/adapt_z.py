from pathlib import Path
import hashlib,ast
root=Path(__file__).resolve().parent
def rd(n):return (root/n).read_text()
def sha(n):return hashlib.sha256((root/n).read_bytes()).hexdigest()
def write(n,t):
 ast.parse(t)
 with (root/n).open('x')as f:f.write(t)
from transfer_text import fixed_height
s=fixed_height(rd('room_runner2.py'))
write('room_runner3.py',s)
s=rd('room_episode2.py').replace(sha('room_runner2.py'),sha('room_runner3.py')).replace('room_runner2.py','room_runner3.py').replace('room_episode2.py','room_episode3.py')
write('room_episode3.py',s)
s=rd('room_batch2.py').replace('room_runner2.py','room_runner3.py').replace('room_episode2.py','room_episode3.py')
write('room_batch3.py',s)
print(sha('room_runner3.py'))
