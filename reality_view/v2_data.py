"""Pair construction. Inputs to the generator always come from the source camera."""
import ctypes as ct
import json
import time
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import numpy as np
import cv2
import torch

from mid_data import DIR as MID, W,H,L, STEPS, DELTA, extract
from mesh import raster, warp
from camera import offset
ROOT=MID.parent/'mid_v2'
DT=np.ctypeslib.ndpointer
STREET=ct.CDLL(str(ROOT/'avenue.so')).avenue
STREET.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*4+[DT('uint8',flags='C_CONTIGUOUS'),DT('float32',flags='C_CONTIGUOUS')]
STREET.restype=None
cv2.setNumThreads(1)


def records():
    for i in range(1032):
        seed=10000+i
        speed,f=np.random.default_rng(seed).uniform([3.0,285.],[13.,365.]).tolist()
        yield dict(id=f'avenue_{i:04}',group=f'avenue_{seed}',seed=seed,domain='sim',
                   K=[f,f,W/2,H/2],speed=speed,frames=L,height=1.5,pitch=10.,
                   light=['day','sunset','overcast','evening'][seed%4],
                   split='test' if i<16 else 'val' if i<32 else 'train')


def camera(r,up,pitch,steps=STEPS):
    rgb=np.empty((len(steps),H,W,3),'uint8')
    depth=np.empty((len(steps),H,W),'float32')
    for i,t in enumerate(steps):
        STREET(W,H,r['K'][0],r['seed'],t,r['speed'],up,np.deg2rad(pitch),rgb[i],depth[i])
    return rgb,depth


def pair(r):
    src,z=camera(r,0.,0.)
    target,d=camera(r,r['height'],r['pitch'])
    return src,target,z,d


def true_disoccluded(r,z,d):
    """Reproject target intersections onto source and check against source Z.
    Only for diagnostics, excludes sky and off-frustum target surfaces.
    """
    f=r['K'][0]
    a=np.deg2rad(r['pitch'])
    c,s=np.float32(np.cos(a)),np.float32(np.sin(a))
    xx,yy=np.meshgrid(np.arange(W,dtype='float32')+.5-W/2,np.arange(H,dtype='float32')+.5-H/2)
    masks=[]
    for p,q in zip(z,d):
        zs=q*(c-s*yy/f)
        u=xx*q/zs+W/2-.5
        v=(q*(s*f+c*yy)-r['height']*f)/zs+H/2-.5
        # A conservative z-test avoids unstable classifications at boundaries.
        ds=cv2.remap(cv2.dilate(p,np.ones((3,3),'uint8')),u.astype('float32'),v.astype('float32'),
                     cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1e5)
        masks.append((q<80)&(ds+np.maximum(.10,zs*.025)<zs))
    return np.stack(masks)


def project(z,k,up=1.5,pitch=10.):
    h,w=z.shape[1:]
    uv=np.full((*z.shape,2),-1.,'float32')
    d=np.full_like(z,np.inf,dtype='float32')
    for i,image in enumerate(z):
        raster(w,h,*k,up,np.deg2rad(pitch),1.08,image,uv[i],d[i])
    return uv,d


def finish(r,raw,taps,z):
    src,target,exact,goal_z=raw
    pose=np.tile(np.eye(4),(L,1,1))
    pose[:,2,3]=STEPS*r['speed']
    uv,d=project(z,r['K'])
    m=np.isfinite(d)
    occluded=true_disoccluded(r,exact,goal_z)
    rec=dict(r,support=float(m.mean()),disoccluded=float(occluded.mean()),
             source_sha256=hashlib.sha256(src.tobytes()).hexdigest(),
             target_sha256=hashlib.sha256(target.tobytes()).hexdigest())
    data=dict(src=src,target=target,src_pose=pose,tgt_pose=pose@DELTA,uv=uv,z_target=d,
              z=z,occluded=occluded,time=STEPS)
    path=ROOT/'pairs'/(r['id']+'.pt')
    torch.save(dict(taps=taps,meta=rec,**{key:torch.from_numpy(a) for key,a in data.items()}),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    if r['seed']<10004:
        w=warp(src[4],uv[4])
        w[~m[4]]=127
        img=np.hstack([src[4],w,target[4]])[:,:,::-1]
        cv2.imwrite(str(ROOT/'previews'/(r['id']+'.jpg')),img)
    return rec


def read(r):
    d=torch.load(ROOT/'pairs'/(r['id']+'.pt'),map_location='cpu',weights_only=True,mmap=True)
    assert all(d['meta'][k]==v for k,v in r.items())
    return d


def build():
    from depth_pro_2 import DepthPro2
    torch.set_num_threads(2)
    weights=Path.home()/'depth-pro-2/DepthPro2-S'
    model=DepthPro2.from_pretrained(str(weights),precision=torch.bfloat16,strict=True).cuda().eval()
    rows=list(records())
    prior={r['source_sha256'] for r in json.loads((MID/'pairs.json').read_text())}
    start=time.monotonic()
    completed={}
    todo=[]
    for r in rows:
        if (ROOT/'pairs'/(r['id']+'.pt')).exists():
            completed[r['id']]=read(r)['meta']
        else:
            todo.append(r)
    print('reused',len(completed),'pending',len(todo))
    waiting=deque()
    with ThreadPoolExecutor(max_workers=6) as workers:
        queue=deque(workers.submit(pair,r) for r in todo[:8])
        for i,r in enumerate(todo):
            raw=queue.popleft().result()
            if i+8<len(todo):
                queue.append(workers.submit(pair,todo[i+8]))
            taps,z=extract(model,raw[0],r['K'])
            waiting.append(workers.submit(finish,r,raw,taps,z))
            if len(waiting)>=6:
                row=waiting.popleft().result()
                completed[row['id']]=row
            if i%20==0:
                print(i,r['id'],round(time.monotonic()-start,1),'seconds',flush=True)
        for future in waiting:
            row=future.result()
            completed[row['id']]=row
    out=[completed[r['id']] for r in rows]
    assert len(set(r['source_sha256'] for r in out)-prior)==len(rows)
    assert len({r['target_sha256'] for r in out})==len(rows)
    (ROOT/'pairs.json').write_text(json.dumps(out,indent=2))
    print('complete',len(out),round(time.monotonic()-start,1))


if __name__=='__main__':
    build()
