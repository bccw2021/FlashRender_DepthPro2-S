"""Causal 3D association. Track ids are predicted, never copied from labels."""
import cv2
from scipy.optimize import linear_sum_assignment
from v9_common import *

cv2.setNumThreads(1)
CAP=24


def detections(p):
    mask=p[...,0]>.3
    z=p[...,3]
    split=np.zeros_like(mask)
    for d in (0,1):
        a,b=(slice(1,None),slice(None)) if d==0 else (slice(None),slice(1,None))
        split[a,b]|=(abs(np.diff(z,axis=d))>1+.11*z[a,b])
    num,cc,stats,_=cv2.connectedComponentsWithStats((mask&~split).astype('uint8'),8)
    candidates=[]
    for j in np.argsort(-stats[1:,-1])[:CAP-1]+1:
        l,t,w,h,n=stats[j]
        if n<12:break
        sub=cc[t:t+h,l:l+w]==j
        q=p[t:t+h,l:l+w][sub]
        avg=q[::max(1,n//300)].mean(0)
        if avg[3]>55 or avg[3]<1 or avg[0]<.55:continue
        candidates.append((j,avg,n))
    lookup=np.zeros(num,'uint8')
    for i,(c,_,_) in enumerate(candidates):lookup[c]=i+1
    return lookup[cc],candidates


def frame(center,heading,down):
    a=heading-np.dot(heading,down)*down
    a=a/max(1e-6,np.linalg.norm(a))
    m=np.eye(4)
    m[:3,:3]=np.stack([np.cross(down,a),down,a],1)
    m[:3,3]=center
    return m


class Tracker:
    """Track in world coordinates, match adjacent sensors to the same identity."""
    def __init__(self,decode=detections):
        self.decode=decode
        self.active={}
        self.serial=0
        self.down=None
        self.clock=None
    def update(self,preds,sensors,stamp):
        if self.down is None:self.down=sensors[0][3][:3,1]
        if self.clock is not None and stamp<=self.clock:raise ValueError('non-monotone frame')
        self.clock=stamp
        now={k:v for k,v in self.active.items() if 0<stamp-v['t']<=250_000_000}
        merged={}
        views=[]
        for c,(p,s) in enumerate(zip(preds,sensors)):
            if s is None:
                views.append(None)
                continue
            rgb,z,k,pose,ts=s
            labels,objects=self.decode(p)
            R=pose[:3,:3]
            delay=(stamp-ts)*1e-9
            obs=[]
            for j,(_,a,n) in enumerate(objects):
                vel=R@np.array([a[7],0.,a[8]])
                direction=R@np.array([a[9],0.,a[10]])
                # Heading continuity may flip this vector in place. Never alias camera extrinsics.
                if np.linalg.norm(direction)<.12:direction=R[:,2].copy()
                direction/=np.linalg.norm(direction)
                center=R@a[1:4]+pose[:3,3]+delay*vel
                obs.append(dict(x=center,v=vel,f=direction,d=a[4:7],z=float(a[3]),n=int(n),j=j+1))
            tracks={**now,**merged}
            keys=list(tracks)
            costs=np.ones((len(obs),len(keys)))*1e3
            if obs and keys:
                old=np.stack([v['x']+v['v']*((stamp-v['t'])*1e-9) for v in tracks.values()])
                xyz=np.stack([o['x'] for o in obs])
                delta=(xyz[:,None]-old)@R
                scale=1+np.array([o['z'] for o in obs])[:,None]*.11
                costs=np.sqrt(delta[...,0]**2+(delta[...,2]/scale)**2+delta[...,1]**2)
                costs+=.25*(1-np.abs(np.stack([o['f'] for o in obs])@np.stack([v['f'] for v in tracks.values()]).T))
            ids={i:keys[j] for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<2.25}
            for i,o in enumerate(obs):
                key=ids.get(i)
                if key is None:
                    self.serial+=1
                    key=self.serial
                o.update(id=key,t=int(stamp),age=1)
                if key in now:
                    b=now[key]
                    dt=(stamp-b['t'])*1e-9
                    motion=R.T@(o['x']-b['x'])/dt
                    motion=np.clip(motion,[-15,-.5,-12],[15,.5,18])
                    vel=(.42*b['v']+.27*o['v']+.31*(R@motion))
                    # Dampen apparent approach and recession from depth noise.
                    if np.linalg.norm(o['v'])<1.25 and np.linalg.norm(b['v'])<2.5:vel*=.32
                    guess=b['x']+vel*dt
                    o['x']=guess+.36*(o['x']-guess)
                    o['v']=vel
                    if np.dot(b['f'],o['f'])<0:o['f']*=-1
                    o['f']=b['f']*.85+o['f']*.15
                    o['f']/=np.linalg.norm(o['f'])
                    o['d']=.8*b['d']+.2*o['d']
                    o['age']=b['age']+1
                if key not in merged or merged[key]['n']<o['n']:merged[key]=o
            views.append((labels,obs))
        self.active={**now,**merged}
        for o in merged.values():o['mat']=frame(o['x'],o['f'],self.down)
        return views,merged


def table(views,tracks,sensors,stamp):
    # One object pose per view-local label. Historical surfaces move with that id.
    ids=np.zeros((3,128,208),'uint8')
    tables=[{} for _ in range(3)]
    for c,v in enumerate(views):
        if v is None:continue
        labels,obs=v
        ids[c]=labels
        for q in obs:
            t=tracks[q['id']]
            mat=t['mat'].copy()
            mat[:3,3]+=(sensors[c][-1]-stamp)*1e-9*t['v']
            tables[c][q['j']]=(q['id'],mat)
    return ids,tables
