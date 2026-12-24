"""All timestamps are signed int64 ns. Poses map OpenCV camera axes to local world."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'results/mid_v7'
V6=ROOT.parent/'mid_v6'
NUS=Path.home()/'mini-reality-view/data/nuscenes'
AV=Path.home()/'data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07'
W,H=416,256
NAMES=['CAM_FRONT','CAM_FRONT_LEFT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT','CAM_FRONT_RIGHT']
RING=['ring_front_center','ring_front_left','ring_side_left','ring_rear_left','ring_rear_right','ring_side_right','ring_front_right']


def load(s):
    return json.loads((ROOT/(s+'.json')).read_text())


def save(s,obj):
    path=ROOT/(s+'.json')
    path.with_suffix('.part').write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2))
    path.with_suffix('.part').replace(path)


def intrinsic(k):
    fx,fy,cx,cy=k
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],float)


class Rig:
    def __init__(self,meta):
        self.name=meta['name']
        self.split=meta['split']
        self.cams=meta['cams']
        self.ts=[np.array(a['ts'],np.int64) for a in self.cams]
        self.poses=[np.asarray(a['pose']) for a in self.cams]
        self.k=[a['K'] for a in self.cams]
        self.files={}
    def get(self,c,i):
        if c not in self.files:
            path=ROOT/'frames'/f'{self.name}_{c}'
            self.files[c]=[np.load(str(path)+s,mmap_mode='r') for s in ('_rgb.npy','_z.npy')]
        a,b=self.files[c]
        return np.array(a[i]),np.array(b[i],dtype=np.float32),self.k[c],self.poses[c][i]
    def before(self,c,t,maxage=110_000_000):
        j=int(self.ts[c].searchsorted(t,side='right'))-1
        if j<0 or t-self.ts[c][j]>maxage:return None
        return j
    def sources(self,c,i):
        t=self.ts[c][i]
        p=(c+1)%len(self.cams)
        q=(c-1)%len(self.cams)
        return [(j,self.before(j,t)) for j in (p,q)]
