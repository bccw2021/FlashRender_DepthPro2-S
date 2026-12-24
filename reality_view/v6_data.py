"""Paired cameras, six balanced groups. All simulator targets are loss/metrics only."""
import ctypes as ct
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
import torch
from v4_labels import render as avenue,cross,W,H,C,I,PTR
from v3_demo import depth_model,KVCache,autocast_for,to_normalized_tensor
from v2_data import project
from v6_diagnose import ROOT

FOLLOW=ct.CDLL(str(ROOT/'follow.so')).follow
FOLLOW.argtypes=[I,I,C,I]+[C]*8+[PTR('uint8'),PTR('float32'),PTR('uint8')]
FOLLOW.restype=None
GROUPS=('street','single','dual','crowd','passing','near')


def records(confirm=False):
    sets=[('confirm',260000,4)] if confirm else [('val',210000,8),('test',220000,8),('train',230000,512)]
    for split,offset,count in sets:
        for i in range(count):
            for j,group in enumerate(GROUPS):
                seed=offset+i*6+j
                # Avoid coupling the group index to light, paint or body style.
                seed=offset+int((seed-offset)*53%(6*count+1))
                rng=np.random.default_rng(seed)
                f=float(rng.uniform(284,367))
                speed=float(rng.uniform(3,13) if j in (0,4) else rng.uniform(.4,3.3))
                cars=[]
                sign=1 if rng.random()<.5 else -1
                def lateral(x,z,v):
                    cars.append([float(v),float(x-v*.2),float(z),0.,4])
                if group=='single':
                    lateral(rng.uniform(-1.8,1.8),rng.uniform(4.6,9.5),sign*rng.uniform(4,11))
                if group in ('dual','crowd'):
                    z=rng.uniform(5.1,7.1)
                    shift=rng.uniform(-.48,.53)
                    lateral(rng.uniform(-1.4,1.4)+sign*5*shift,z,sign*rng.uniform(3.8,7.5))
                    lateral(rng.uniform(-1.8,1.8)-sign*5*shift,z+rng.uniform(3.1,5.2),-sign*rng.uniform(4,7.8))
                    if group=='crowd':
                        lateral(rng.uniform(-3.5,3.5),z+rng.uniform(6.7,9.8),sign*rng.uniform(2.5,8))
                if group=='passing':
                    if i%2:cars.append([float(-.55*sign),float(sign*rng.uniform(2.4,3.4)),float(rng.uniform(4.4,7.4)),float(speed+rng.uniform(3,8)),3])
                    else:cars.append([float(rng.uniform(-.9,.9)),float(rng.uniform(-.8,.8)),float(rng.uniform(6.2,10.2)),float(speed+rng.uniform(-1.5,1.5)),3])
                if group=='near':
                    if i%2:lateral(rng.uniform(-2.2,2.2),rng.uniform(3.7,5.1),sign*rng.uniform(2,8))
                    else:cars.append([float(rng.uniform(-.7,.7)),float(sign*rng.uniform(.1,1.9)),float(rng.uniform(4.5,6.1)),float(speed+.4),3])
                n=9
                if confirm and group=='dual':
                    n=33
                    speed=float(rng.uniform(.5,1.3))
                    v=sign*float(rng.uniform(4,6.2))
                    u=-sign*float(rng.uniform(4.3,6.5))
                    cars=[[v,-v*float(rng.uniform(.59,.80)),float(rng.uniform(5.8,6.8)),0.,4],
                          [u,-u*float(rng.uniform(.83,1.02)),float(rng.uniform(9.7,11.1)),0.,4]]
                yield dict(id=f'{split}_{i:03}_{group}',group=group,seed=seed,split=split,
                           K=[f,f,W/2,H/2],speed=speed,cars=cars,frames=n,height=1.5,pitch=10.)


def render(r,up,pitch):
    n=r['frames']
    rgb=np.empty((n,H,W,3),'uint8')
    z=np.empty((n,H,W),'float32')
    mask=np.zeros_like(z,'uint8')
    ids=np.zeros_like(mask)
    car=np.empty((H,W),'uint8')
    vel=np.empty((H,W,2),'int8')
    for i in range(n):
        args=(W,H,r['K'][0],r['seed'],i/20,r['speed'],up,math.radians(pitch))
        avenue(*args,rgb[i],z[i],mask[i],vel)
        for j,(vx,x,d,vz,cls) in enumerate(r['cars'],1):
            if cls==4:cross(*args,x,vx,d,rgb[i],z[i],car)
            else:FOLLOW(*args,x,vx,d,vz,rgb[i],z[i],car)
            m=car>0
            ids[i][m]=j
            mask[i][m]=cls
    return rgb,z,mask,ids


def pair(r):
    src,depth,labels,inst=render(r,0,0)
    target,target_z,goal,target_ids=render(r,1.5,10)
    pose=np.tile(np.eye(4),(r['frames'],1,1))
    pose[:,2,3]=np.arange(len(src))*r['speed']/20
    return dict(src=src,target=target,src_pose=pose,exact=depth.clip(.1,150).astype('float16'),
                goal_z=target_z.clip(.1,150).astype('float16'),labels=labels,goal=goal,instances=inst,target_instances=target_ids)


@torch.inference_mode()
def predict(depth,r,src):
    cache=KVCache(16)
    z=[]
    for frame in src:
        x=to_normalized_tensor(frame,torch.device('cuda'))[None]
        with autocast_for(x.device,depth.precision)():
            taps,grid=depth.encoder.encode(x,cache)
        z.append(r['K'][0]/(W*depth.decode_frame(taps,grid)[0,0]))
    return torch.stack(z).float().cpu().numpy()


def save(r,d,z):
    assert (z>0).all() and np.isfinite(z).any()  # Infinite sky is valid for zero disparity.
    uv,zt=project(z,r['K'])
    d.update(z=z,uv=uv,z_target=zt)
    meta=dict(r,source_sha256=hashlib.sha256(d['src'].tobytes()).hexdigest(),
              target_sha256=hashlib.sha256(d['target'].tobytes()).hexdigest())
    path=ROOT/'data'/(r['id']+'.pt')
    torch.save(dict(meta=meta,**{k:torch.from_numpy(v) for k,v in d.items()}),path.with_suffix('.part'))
    path.with_suffix('.part').replace(path)
    return meta


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--confirm',action='store_true')
    confirm=parser.parse_args().confirm
    jobs=list(records(confirm))
    assert len({r['seed'] for r in jobs})==len(jobs)==(24 if confirm else 3168)
    (ROOT/('confirm_schedule.json' if confirm else 'schedule.json')).write_text(json.dumps(jobs,indent=2))
    start=time.monotonic()
    done={}
    todo=[]
    for r in jobs:
        path=ROOT/'data'/(r['id']+'.pt')
        if path.exists():
            meta=torch.load(path,weights_only=True,mmap=True)['meta']
            assert all(meta[k]==v for k,v in r.items())
            done[r['id']]=meta
        else:todo.append(r)
    print('remaining',len(todo))
    if todo:
        model=depth_model()
        with ThreadPoolExecutor(max_workers=7) as pool:
            waiting=deque(pool.submit(pair,r) for r in todo[:10])
            writing=deque()
            for i,r in enumerate(todo):
                d=waiting.popleft().result()
                if i+10<len(todo):waiting.append(pool.submit(pair,todo[i+10]))
                z=predict(model,r,d['src'])
                writing.append(pool.submit(save,r,d,z))
                if len(writing)>5:
                    meta=writing.popleft().result()
                    done[meta['id']]=meta
                if i in (0,5,20) or (i+1)%50==0:print(i+1,r['id'],round(time.monotonic()-start,2))
            for f in writing:
                meta=f.result()
                done[meta['id']]=meta
    assert len({r['source_sha256'] for r in done.values()})==len(jobs)
    (ROOT/('confirm.json' if confirm else 'data.json')).write_text(json.dumps([done[r['id']] for r in jobs],indent=2))
    print('complete',len(done),round(time.monotonic()-start,2))


if __name__=='__main__':main()
