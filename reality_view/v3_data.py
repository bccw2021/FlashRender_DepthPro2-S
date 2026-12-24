"""Independent crossing-car pairs with loss and evaluation masks kept out of the network inputs."""
import ctypes as ct
import json
import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from v2_data import ROOT as V2,camera,project,true_disoccluded,DELTA,W,H
from mid_data import extract
ROOT=V2.parent/'mid_v3'
cv2.setNumThreads(1)


def records():
    for i in range(288):
        seed=70100+i
        rng=np.random.default_rng(seed)
        f=float(rng.uniform(288,358))
        vel=float(rng.uniform(5,11))*(-1 if i%2 else 1)
        yield dict(id=f'cross_{i:03}',seed=seed,group=f'crossing{seed}',domain='sim',frames=9,
                   split='test' if i<16 else 'val' if i<32 else 'train',
                   K=[f,f,W/2,H/2],height=1.5,pitch=10.,speed=float(rng.uniform(.5,3.1)),
                   center=float(-.2*vel+rng.uniform(-1.45,1.45)),velocity=vel,
                   distance=float(rng.uniform(4.7,9.2)),actor=['pickup','van','car'][seed%3])


def pair(r):
    times=np.arange(9)/20.
    def view(up,pitch):
        rgb,z=camera(r,up,pitch,times)
        car=np.empty_like(z,dtype='uint8')
        for j,t in enumerate(times):
            VEHICLE(W,H,r['K'][0],r['seed'],t,r['speed'],up,math.radians(pitch),
                    r['center'],r['velocity'],r['distance'],rgb[j],z[j],car[j])
        return rgb,z,car.astype(bool)
    src,p,near=view(0.,0.)
    dst,q,actor=view(1.5,10.)
    # Where would the source actor be copied by a pure rotation? Subtract
    # the actual target actor and its 2-pixel boundary from this diagnostic.
    f=r['K'][0]
    y,x=np.indices((H,W),dtype='float32')
    y=(y+.5-H/2)/f
    c,s=math.cos(math.radians(10)),math.sin(math.radians(10))
    u=(x+.5-W/2)/(c-s*y)+W/2-.5
    v=f*(s+c*y)/(c-s*y)+H/2-.5
    def remap(a):return cv2.remap(a,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    ghost=np.stack([remap(a.astype('uint8')).astype(bool)&
            ~cv2.dilate(b.astype('uint8'),np.ones((5,5),'uint8')).astype(bool)
            for a,b in zip(near,actor)])
    pose=np.tile(np.eye(4),(9,1,1))
    pose[:,2,3]=times*r['speed']
    return dict(src=src,target=dst,src_pose=pose,tgt_pose=pose@DELTA,time=times,
                occluded=true_disoccluded(r,p,q),actor=actor,ghost=ghost,
                rotation=np.stack([remap(a) for a in src]))


def finish(r,a,taps,z):
    uv,d=project(z,r['K'])
    a.update(z=z,z_target=d,uv=uv)
    rec=dict(r,source_sha256=hashlib.sha256(a['src'].tobytes()).hexdigest(),
             target_sha256=hashlib.sha256(a['target'].tobytes()).hexdigest(),
             support=float(np.isfinite(d).mean()))
    assert (a['ghost']&~np.isfinite(d)).sum()>100 and a['actor'].any()
    path=ROOT/'cross'/(r['id']+'.pt')
    data={k:torch.from_numpy(v) for k,v in a.items()}
    torch.save(dict(meta=rec,taps=taps,**data),path.with_suffix('.part'))
    path.with_suffix('.part').replace(path)
    if r['seed'] in (70100,70101,70102,70120,70132):
        overlay=a['target'][4].copy()
        overlay[a['ghost'][4]]=[240,154,45]
        overlay[a['actor'][4]]=[85,192,174]
        cv2.imwrite(str(ROOT/(r['id']+'.jpg')),np.hstack([a['src'][4],a['target'][4],overlay])[:,:,::-1])
    return rec


def run():
    from depth_pro_2 import DepthPro2
    global VEHICLE
    VEHICLE=ct.CDLL(str(ROOT/'crossing.so')).crossing
    arr=np.ctypeslib.ndpointer
    VEHICLE.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*7+[
        arr('uint8',flags='C_CONTIGUOUS'),arr('float32',flags='C_CONTIGUOUS'),arr('uint8',flags='C_CONTIGUOUS')]
    VEHICLE.restype=None
    model=DepthPro2.from_pretrained(str(Path.home()/'depth-pro-2/DepthPro2-S'),
                                  strict=True,precision=torch.bfloat16).cuda().eval()
    todo=[]
    done={}
    for r in records():
        path=ROOT/'cross'/(r['id']+'.pt')
        if path.exists():
            meta=torch.load(path,weights_only=True,mmap=True)['meta']
            assert all(v==meta[k] for k,v in r.items())
            done[r['id']]=meta
        else:todo.append(r)
    t0=time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs=[pool.submit(pair,r) for r in todo[:6]]
        saving=[]
        for i,r in enumerate(todo):
            a=jobs.pop(0).result()
            if i+6<len(todo):jobs.append(pool.submit(pair,todo[i+6]))
            taps,z=extract(model,a['src'],r['K'])
            saving.append(pool.submit(finish,r,a,taps,z))
            if len(saving)>=5:
                rec=saving.pop(0).result()
                done[rec['id']]=rec
            if not i%20:print(i,r['id'],round(time.monotonic()-t0,1))
        for job in saving:
            rec=job.result()
            done[rec['id']]=rec
    result=[done[r['id']] for r in records()]
    assert len({r['source_sha256'] for r in result})==len(result)
    (ROOT/'cross.json').write_text(json.dumps(result,indent=2))
    print('complete',len(result))


if __name__=='__main__':run()
