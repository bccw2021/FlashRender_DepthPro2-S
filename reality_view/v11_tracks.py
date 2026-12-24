"""Causal world-space velocity fit. Keep original assignment fixed in the ablation."""
from collections import deque
import numpy as np
from v9_tracks import Tracker,frame


class Trajectories(Tracker):
    def __init__(self,fn):
        self.fn=fn
        self.history={}
        super().__init__(self.capture)

    def capture(self,p):
        labels,det=self.fn(p)
        self.raw.append(det)
        return labels,det

    def update(self,preds,sensors,stamp):
        self.raw=[]
        masks,current=super().update(preds,sensors,stamp)
        self.unfitted=current
        self.history={k:q for k,q in self.history.items() if k in self.active}
        obs={}
        it=iter(self.raw)
        for cam,s in zip(masks,sensors):
            if s is None:continue
            R=s[3][:3,:3]
            dt=(stamp-s[4])*1e-9
            for (_,a,n),o in zip(next(it),cam[1]):
                k=o['id']
                if k in obs and n<=obs[k][0]:continue
                v=R@np.array([a[7],0.,a[8]])
                center=R@a[1:4]+s[3][:3,3]+v*dt
                direction=R@np.array([a[9],0.,a[10]])
                obs[k]=(n,center,v,direction)
        result={}
        for k,old in current.items():
            item=old.copy()
            _,x,v,f=obs[k]
            q=self.history.setdefault(k,deque(maxlen=10))
            if q and stamp-q[-1][0]>150_000_000:q.clear()
            while q and stamp-q[0][0]>480_000_000:q.popleft()
            q.append((stamp,x,v,f))
            if len(q)>=4:
                t=np.array([(e[0]-stamp)*1e-9 for e in q])
                pos,vel,heading=np.asarray([e[1:] for e in q]).transpose(1,0,2)
                w=np.exp(t*2.)
                # Two iterations of a Huber-weighted line fit, including a velocity prior.
                prior=np.median(vel,axis=0)
                for _ in range(2):
                    u=w/w.sum()
                    dt=t-t@u
                    scale=(dt*dt)@u
                    rate=((dt*u)@pos+.004*prior)/(scale+.004)
                    origin=u@pos-rate*(t@u)
                    residual=np.linalg.norm(pos-origin-t[:,None]*rate,axis=1)
                    w=np.exp(t*2.)/np.maximum(1.,residual/.5)
                rate-=self.down*(rate@self.down)
                if np.linalg.norm(rate)<28 and np.median(residual)<1.3:
                    confidence=np.clip(scale/.014,.2,.85)/(1+np.median(residual))
                    speed=confidence*rate+(1-confidence)*prior
                    if np.linalg.norm(rate)<1.45 and np.linalg.norm(prior)<1.25:speed*=.15
                    direction=w@heading/w.sum()
                    if np.linalg.norm(direction)<.18:direction=old['f']
                    if np.linalg.norm(speed)>2.3:
                        motion=speed/np.linalg.norm(speed)
                        if direction@motion<0:direction=-direction
                        direction=direction*.33+motion*.67
                    direction=direction-self.down*(direction@self.down)
                    if np.linalg.norm(direction)>.05:
                        item['f']=direction/np.linalg.norm(direction)
                    item['v']=speed
                    # Keep the existing center if the fit is inconsistent with the observation.
                    if np.linalg.norm(origin-old['x'])<2.:
                        item['x']=.55*old['x']+.45*origin
            # Preserve a continuous rotation basis even if the predicted front/back sign changes.
            axis=item['f']
            if axis@old['f']<0:axis=-axis
            item['mat']=frame(item['x'],axis,self.down)
            result[k]=item
        return masks,result
