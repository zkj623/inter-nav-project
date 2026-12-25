"""All artifacts stay on the data volume. No evaluation labels are imported by the policy."""
from pathlib import Path
import os,json,csv,hashlib,sys,math
import numpy as np
V=Path(os.environ['V'])
ROOT=Path(os.environ['LAB'])
TR=Path(os.environ['TR'])
X=Path(os.environ['X'])
C=Path(os.environ['CODE'])
R=ROOT/'results'
cams=['head_front','wrist_left','wrist_right']
limits=((42,182),(19,204),(19,204))
rooms=('S01-T08','S03-T06','S04-T07','S05-T03')
ck=X/'runs/wb19c/step_065000.pt'
cksha='642a32b9a33655580570c0e4d7c3b0cb92452db32b8aab6c29eb28f712a12e04'
assert V.is_absolute() and V.resolve().is_relative_to(ROOT.resolve()) and V.stat().st_dev!=Path('/').stat().st_dev
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def save(p,d):
 p=Path(p);assert p.resolve().is_relative_to(V)
 with p.open('x')as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist()if hasattr(x,'tolist')else str(x))
def table(p,values):
 assert values and Path(p).resolve().is_relative_to(V)
 with Path(p).open('x',encoding='utf-8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
def raw_task(tid):
 return 'scene0803' if tid==rooms[0]else 'extra_'+tid.lower().replace('-','')+'_live'
def room(tid):
 assert tid in rooms
 return 'room_'+tid.lower().replace('-','')+'_v2'
def official():
 assert sha(ck)==cksha
 assert sha(X/'g2_act_model.py')==sha(C/'act/woven/g2_act_model.py')
 sys.path.insert(0,str(X))
 from g2_act_model import make_model,normalize_images
 import torch
 state=torch.load(ck,map_location='cpu',weights_only=True)
 assert state['stats']==read(X/'runs/wb19c/stats.json')
 assert state['stats']['assets']==['basket_woven'] and state['config']['chunk']==50
 model=make_model(50)
 model.load_state_dict(state['model'],strict=True)
 model.eval()
 return model,normalize_images,state['stats']['norm_by_asset']['basket_woven']
