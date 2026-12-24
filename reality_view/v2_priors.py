"""Freeze v1. Cache actual 4-NFE FlashRender outputs for condition training and evaluation."""
import argparse
import hashlib
import json
import time
import numpy as np
import torch
from safetensors.torch import load_file
from mid_model import load_model
from mid_cache import PROMPT
from v2_data import ROOT, MID, read

WEIGHTS=MID/'mid_v1/geometry_adapter.safetensors'


def jobs():
    rows=json.loads((ROOT/'pairs.json').read_text())
    # Balanced lighting in this fixed set. No evaluation windows in the training pool.
    for r in rows[32:96]+rows[16:32]+rows[:16]:
        yield 'sim',r,9
    for r in json.loads((MID/'pairs.json').read_text()):
        if r['domain']=='road' and r['split']=='train' and int(r['id'][-2:])<20:
            yield 'road',r,9
    clips=json.loads((ROOT/'clips/manifest.json').read_text())
    for t in (17,33,81):
        for r in clips:
            if r['id']=='city832' or (t!=81 and r['id'] not in ('city','sim50504')):continue
            yield 'long',r,t
    yield 'full',next(r for r in clips if r['id']=='city832'),81


def sample(kind,r):
    if kind=='sim':return read(r)
    path=(MID/'pairs' if kind=='road' else ROOT/'clips')/(r['id']+'.pt')
    data=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
    assert data['meta']==r
    return data


def pack(pose,k,h,w):
    fx,fy,cx,cy=k
    intr=torch.tensor([0,fx/w,fy/h,cx/w,cy/h,0,0]).expand(len(pose),-1)
    return torch.cat([intr,pose[:,:3].flatten(1)],1).unsqueeze(0).float().cuda()


@torch.no_grad()
def prior(pipe,data,k,n):
    src=data['src'][:n]
    h,w=src.shape[1:3]
    video=src.permute(3,0,1,2).float().unsqueeze(0)/127.5-1
    a,b=data['src_pose'][:n],data['tgt_pose'][:n]
    offset=(torch.linalg.inv(a)@b)[:,:3].flatten(1).unsqueeze(0)
    residual=pipe.dit.geometry_adapter(data['taps'][:,:n].cuda().float().unsqueeze(1).unbind(0),
                                       data['uv'][:n].cuda()[None],data['z_target'][:n].cuda()[None])
    assert residual.shape==(1,(1+(n-1)//4)*(h//16)*(w//16),1536)
    assert torch.isfinite(residual).all()
    frames=pipe(prompt=PROMPT,first_frame=video[:,:,0],cond_video=video,seed=0,
                traj=pack(b,k,h,w),traj_cond=pack(a,k,h,w),rel_poses=offset.float().cuda(),
                height=h,width=w,num_frames=n,num_inference_steps=4,inference_mode='any',
                geo_residual=residual,progress_bar_cmd=lambda x:x)
    result=torch.from_numpy(np.stack([np.asarray(im) for im in frames]))
    assert result.shape==src.shape
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=['sim','road','long','full'])
    args=parser.parse_args()
    digest=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    pipe=None
    start=time.monotonic()
    for kind,rec,t in jobs():
        if args.only and kind!=args.only:continue
        name=rec['id']
        path=ROOT/'priors'/f'{name}_{t}.pt'
        meta=dict(id=name,group=rec['group'],split=rec['split'],frames=t,source=rec['source_sha256'],
                  seed=0,prompt=PROMPT,weights=digest,nfe=4)
        if path.exists() and torch.load(path,mmap=True,weights_only=True)['meta']==meta:continue
        if pipe is None:
            pipe=load_model(live=True)
            net=pipe.dit.geometry_adapter
            net.load_state_dict(load_file(WEIGHTS))
            net.eval().requires_grad_(False)
        data=sample(kind,rec)
        t0=time.monotonic()
        raw=prior(pipe,data,rec['K'],t)
        secs=time.monotonic()-t0
        torch.save(dict(meta=meta,raw=raw,seconds=secs),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        print(name,t,'frames',round(secs,2),'sec','elapsed',round(time.monotonic()-start,2),
              'GiB',round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
        del data,raw
        if t>=17:torch.cuda.empty_cache()
    print('complete',flush=True)


if __name__=='__main__':main()
