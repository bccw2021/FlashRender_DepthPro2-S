"""Build causal temporal inputs from observed RGB-D only, preserving V7's holes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import ctypes as ct
from v8_common import *
from v7_project import geometry
from camera import offset
from v8_depth import model

project=ct.CDLL(str(ROOT/'memory.so')).memory8
project.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
project.restype=None
LAGS=(1,2,4,8,12)
GAP=670_000_000
DELTA=offset(1.5,10.)


class Bank:
    """Store past frames as calibrated depth images and poses, never the synthesized view."""
    def __init__(self):
        self.past=deque(maxlen=max(LAGS))

    def step(self,stamp,sensors,hole):
        if self.past and stamp<=self.past[-1][0]:raise ValueError('timestamps must increase')
        k,pose=sensors[0][2:4]
        dest=pose@DELTA
        group=[(stamp,sensors)]+[self.past[-i] for i in LAGS if i<=len(self.past) and stamp-self.past[-i][0]<=GAP]
        n=len(group)
        out=np.zeros((H,W,6),'uint8')
        depth=np.zeros((H,W),'float32')
        if n>2:
            matrix=np.zeros((n,3,3,4),'float32')
            rgb=np.zeros((n,3),np.uintp)
            z=np.zeros_like(rgb)
            ages=np.array([min(255,round(255*(stamp-t)/GAP)) for t,_ in group],dtype='uint8')
            # Repeated side timestamps can only vote once, including current observations.
            seen=set()
            for j,(t,views) in enumerate(group):
                for c,s in enumerate(views):
                    if s is None:continue
                    a,d,l,p,ts=s
                    if (c,ts) in seen or stamp-ts>GAP:continue
                    assert ts<=t and a.flags.c_contiguous and d.flags.c_contiguous and d.dtype==np.float32
                    seen.add((c,ts))
                    matrix[j,c]=geometry(l,p,k,dest)
                    rgb[j,c]=a.ctypes.data
                    z[j,c]=d.ctypes.data
            mask=np.ascontiguousarray(hole,dtype='uint8')
            project(W,H,n,*(a.ctypes.data for a in (matrix,rgb,z,mask,ages,out,depth)))
        self.past.append((stamp,sensors))
        return out,depth


def encode(v6,v7,hole,side,mem):
    return np.concatenate([v6,v7,(hole[...,None]*255).astype('uint8'),(side[...,None]*255).astype('uint8'),mem],-1)


def accumulate(item):
    r,a,z=item
    key=r['id']
    k=r['K']
    bank=Bank()
    result=[]
    depths=[]
    for i,pose in enumerate(a['pose']):
        stamp=i*50_000_000
        sensors=[]
        for j,x in enumerate([0.,-.72,.72]):
            p=pose.copy()
            p[:3,3]+=pose[:3,0]*x
            sensors.append((a['rgb'][i,j],z[i,j],k,p,stamp))
        mem,depth=bank.step(stamp,sensors,a['hole'][i])
        result.append(encode(a['v6'][i],a['v7'][i],a['hole'][i],a['side'][i],mem))
        depths.append(depth)
    return np.stack(result),np.array(depths,dtype='float16')


def build(item):
    key=item[0]['id']
    result,z=accumulate(item)
    np.save(ROOT/'data'/(key+'.depth.npy'),z)
    path=ROOT/'data'/(key+'.x.npy')
    with path.with_suffix('.part').open('wb') as f:np.save(f,result)
    path.with_suffix('.part').replace(path)
    return key


def prepare(r):
    with np.load(ROOT/'data'/(r['id']+'.src.npz')) as data:a=dict(data)
    a['rgb']=np.ascontiguousarray(a['rgb'])
    z=a.pop('z').reshape(-1,H,W)
    corrected=np.concatenate([align.correct(part,[r['K']]*len(part)) for part in np.array_split(z,(len(z)+11)//12)])
    return r,a,corrected.reshape(-1,3,H,W)


if __name__=='__main__':
    align=model()
    jobs=[r for r in load('schedule') if not (ROOT/'data'/(r['id']+'.x.npy')).exists()]
    start=monotonic()
    with ThreadPoolExecutor(max_workers=5) as pool:
        queue=deque()
        for i,r in enumerate(jobs):
            queue.append(pool.submit(build,prepare(r)))
            if len(queue)>6:queue.popleft().result()
            if i%20==0:print(i,r['id'],round(monotonic()-start,2))
        for f in queue:f.result()
    print('complete',len(jobs))
