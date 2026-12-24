"""Five independently rendered cameras per source. Ground truth never enters controls."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from camera import offset
from mid_data import W,H,L,STEPS,raster,extract
from v12_vision import ROOT,MID,dataset,read

OUT=ROOT/'fusion_v13'
VIEWS=dict(low=(.5,10.),mid=(1.5,10.),high=(2.5,10.),flat=(1.5,5.),steep=(1.5,15.))


def save(key,obj):
    path=OUT/(key+'.json')
    path.with_suffix('.partial').write_text(json.dumps(obj,indent=2,allow_nan=False))
    path.with_suffix('.partial').replace(path)


def load(key):
    return json.loads((OUT/(key+'.json')).read_text())


def render(seed,f,speed,up,pitch):
    street=ct.CDLL(str(OUT/'street.so')).street_depth
    street.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*4+[
        np.ctypeslib.ndpointer(t,flags='C_CONTIGUOUS') for t in ['uint8','float32']]
    street.restype=None
    rgb=np.empty((L,H,W,3),'uint8')
    depth=np.empty((L,H,W),'float32')
    for i,t in enumerate(STEPS):
        street(W,H,f,seed,t,speed,up,math.radians(pitch),rgb[i],depth[i])
    return rgb,depth


def project(z,k,up,pitch):
    uv=np.full((*z.shape,2),-1.,np.float32)
    dest=np.full_like(z,np.inf)
    for i,depth in enumerate(z):
        raster(W,H,*k,up,math.radians(pitch),1.08,depth,uv[i],dest[i])
    return uv,dest


def visibility(src_z,tgt_z,f,up,pitch):
    """Conservative target surface visibility, excluding sky and out-of-frustum rays."""
    a=np.deg2rad(pitch)
    c,s=np.float32(np.cos(a)),np.float32(np.sin(a))
    x,y=np.meshgrid(np.arange(W,dtype='float32')+.5-W/2,np.arange(H,dtype='float32')+.5-H/2)
    visible,hidden=[],[]
    for src,z in zip(src_z,tgt_z):
        d=z*(c-s*y/f)
        u=x*z/d+W/2-.5
        v=(z*(c*y+s*f)-up*f)/d+H/2-.5
        inside=(d>.1)&(z<80)&(u>=1)&(u<W-2)&(v>=1)&(v<H-2)
        nearest=cv2.remap(src,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1e5)
        tol=np.maximum(.10,d*.025)
        visible.append(inside&(np.abs(d-nearest)<tol))
        far=cv2.remap(cv2.dilate(src,np.ones((3,3),'uint8')),u,v,cv2.INTER_NEAREST)
        hidden.append(inside&(far+tol<d))
    return np.stack(visible),np.stack(hidden)


def sha_rgb(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def source(r):
    if 'view' not in r:
        d=read(MID/'pairs'/(r['id']+'.pt'))
        assert d['meta']==r
        return d
    a=read(OUT/'pairs'/(r['group']+'.pt'))
    b=read(OUT/'pairs'/(r['id']+'.pt'))
    assert b['meta']==r and a['source_sha256']==r['source_sha256']
    return dict(**a,**b)


@torch.no_grad()
def build():
    from depth_pro_2 import DepthPro2
    model=DepthPro2.from_pretrained(str(Path.home()/'depth-pro-2/DepthPro2-S'),
                                    strict=True,precision=torch.bfloat16).cuda().eval()
    old=dataset()
    seen={r['source_sha256'] for r in old}
    rows=[]
    for i in range(12):
        seed=130601+i
        split='train' if i<8 else ('val' if i==8 else 'test')
        group=f'cam{i:02}'
        rng=np.random.default_rng(seed)
        speed,f=rng.uniform(4.,14.),rng.uniform(288.,360.)
        k=[float(f),float(f),W/2,H/2]
        src,z=render(seed,f,speed,0.,0.)
        p=np.tile(np.eye(4),(L,1,1))
        p[:,2,3]=speed*STEPS
        digest=sha_rgb(src)
        assert digest not in seen
        seen.add(digest)
        taps,depth=extract(model,src,k)
        torch.save(dict(src=torch.from_numpy(src),src_pose=torch.from_numpy(p),taps=taps,
                        source_sha256=digest),OUT/'pairs'/(group+'.pt'))
        for name,(up,pitch) in VIEWS.items():
            rgb,d=render(seed,f,speed,up,pitch)
            uv,zt=project(depth,k,up,pitch)
            vis,hidden=visibility(z,d,f,up,pitch)
            assert vis.mean()>.1 and not np.any(vis&hidden)
            rec=dict(id=group+'_'+name,group=group,view=name,domain='sim',split=split,
                     seed=seed,K=k,speed=float(speed),height_m=up,pitch_deg=pitch,
                     source_sha256=digest,target_sha256=sha_rgb(rgb),visible=float(vis.mean()),
                     occluded=float(hidden.mean()),support=float(np.isfinite(zt).mean()))
            a=dict(target=rgb,uv=uv,z_target=zt,tgt_pose=p@offset(up,pitch),visible=vis,hidden=hidden)
            torch.save(dict(meta=rec,**{k:torch.from_numpy(v) for k,v in a.items()}),
                       OUT/'pairs'/(rec['id']+'.pt'))
            rows.append(rec)
        print(group,split,round(speed,1),[round(r['occluded'],4) for r in rows[-5:]])
    # Hold out entire trips, use legacy tests for direct comparisons with V12.
    train_roads=[r for r in old if r['domain']=='road' and r['split']=='train']
    indices=np.random.default_rng(1301).choice(len(train_roads),8,replace=False)
    rows.extend(train_roads[i] for i in indices)
    rows.extend(r for r in old if r['id']=='road_00' or r['split']=='test')
    assert len(rows)==82
    save('pairs',rows)
    print('complete',len(rows))


if __name__=='__main__':build()
