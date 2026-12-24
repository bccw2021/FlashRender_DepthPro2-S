"""New test-only cameras and multiple crossing vehicles with visible instance masks."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import torch
import cv2
import numpy as np
from v5_motion import ROOT,V4
from v4_render import prepare,models,inputs,byte
from v3_demo import depth_model
import v3_data
from v2_data import camera,project,true_disoccluded,DELTA
from depth_pro_2.network.encoder import KVCache,autocast_for
from depth_pro_2.model import to_normalized_tensor

vehicle=ct.CDLL(str(V4.parent/'mid_v3/crossing.so')).crossing
arr=np.ctypeslib.ndpointer
vehicle.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*7+[arr('uint8'),arr('float32'),arr('uint8')]
vehicle.restype=None
v3_data.VEHICLE=vehicle


def render(r,ts,up,pitch):
    rgb,z=camera(r,up,pitch,ts)
    ids=np.zeros(z.shape,'uint8')
    for i,t in enumerate(ts):
        for j,(v,center,dist) in enumerate(r.get('cars',[]),1):
            car=np.empty_like(ids[i])
            vehicle(416,256,r['K'][0],r['seed'],t,r['speed'],up,math.radians(pitch),
                    center,v,dist,rgb[i],z[i],car)
            ids[i][car>0]=j
    return rgb,z,ids


def new_cases():
    for i in range(40):
        seed=135700+i
        rng=np.random.default_rng(seed)
        f=float(rng.uniform(288,358))
        multi=i>=32
        cross=16<=i<32
        n=33 if multi else 9
        meta=dict(id=f'hold_{i:02}',seed=seed,group='new_multi' if multi else 'new_cross' if cross else 'new_street',
                  domain='sim',split='test',frames=n,K=[f,f,208.,128.],height=1.5,pitch=10.,
                  speed=float(rng.uniform(.5,1.0) if multi else rng.uniform(.5,3.1) if cross else rng.uniform(3,13)))
        sign=(-1 if i%2 else 1)
        if multi:
            v=sign*float(rng.uniform(4,6))
            u=-sign*float(rng.uniform(4.5,6.5))
            meta['cars']=[[v,-v*.69,6.2],[u,-u*.96,10.3]]
        elif cross:
            v=sign*float(rng.uniform(5,11))
            c=float(-.2*v+rng.uniform(-1.45,1.45))
            dist=float(rng.uniform(4.7,9.2))
            meta.update(cars=[[v,c,dist]],velocity=v,center=c,distance=dist)
        yield meta


@torch.inference_mode()
def generate(depth,nets,r):
    n=r['frames']
    ts=np.arange(n)/20.
    rgb,z,ids=render(r,ts,0.,0.)
    target,q,actor=render(r,ts,1.5,10.)
    pose=np.tile(np.eye(4),(n,1,1))
    pose[:,2,3]=ts*r['speed']
    data=dict(src=rgb,target=target,occluded=true_disoccluded(r,z,q),src_pose=pose,instances=ids)
    if 'velocity' in r:
        ref=v3_data.pair(r)
        assert np.array_equal(ref['src'],rgb) and np.array_equal(ref['target'],target)
        for key in ('ghost','actor','rotation'):data[key]=ref[key]
    if 'cars' in r:data['target_instances']=actor
    cache=KVCache(16)
    stack=[]
    for frame in rgb:
        x=to_normalized_tensor(frame,torch.device('cuda'))[None]
        with autocast_for(x.device,depth.precision)():
            taps,grid=depth.encoder.encode(x,cache)
        stack.append((r['K'][0]/(416*depth.decode_frame(taps,grid)[0,0])).cpu().numpy())
    z=np.stack(stack)
    uv,zt=project(z,r['K'])
    data.update(uv=uv,z=z,z_target=zt)
    d={k:torch.from_numpy(v) for k,v in data.items()}
    m,net=nets
    c=prepare(m,inputs(d),r['K'])
    d.update(v4=byte(net(c)),v4_vel=(c['motion'][:,1:3]*8).round().to(torch.int8).cpu(),
             meta=dict(r,source_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
    return d


if __name__=='__main__':
    depth=depth_model()
    nets=models()
    manifest=[]
    for r in new_cases():
        path=ROOT/'extra'/(r['id']+'.pt')
        if not path.exists():
            d=generate(depth,nets,r)
            torch.save(d,path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        m=torch.load(path,mmap=True,weights_only=True)['meta']
        assert all(m[k]==v for k,v in r.items())
        manifest.append(m)
        print(r['id'],r['frames'])
    (ROOT/'extra.json').write_text(json.dumps(manifest,indent=2))
    print('complete')
