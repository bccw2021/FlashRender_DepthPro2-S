"""Run the frozen render and completion ablations. Never use GT except in evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from v2_data import ROOT, MID, read
from v2_model import HoleDecoder,full_video,prepare,byte
from mid_report import compose
cv2.setNumThreads(1)


def cases():
    for r in json.loads((ROOT/'pairs.json').read_text()):
        if r['split']=='test':yield r,9
    for r in json.loads((ROOT/'clips/manifest.json').read_text()):
        if r['id'] in ['city','sim50504']:
            yield r,17
            yield r,33
        if r['id'] in ['city','highway','night','city832']:
            yield r,9
        yield r,81


def inputs(r,t):
    name=r['id']
    if r['frames']==9:d=read(r)
    else:
        d=torch.load(ROOT/'clips'/(name+'.pt'),mmap=True,weights_only=True,map_location='cpu')
        assert d['meta']==r
    if t==9 and r['domain']=='road':
        old=MID/'mid_v1'/('full/city.npz' if name=='city832' else 'eval/'+name+'.npz')
        with np.load(old) as a:
            assert np.array_equal(d['src'][:t].numpy(),a['source'])
            assert np.array_equal(d['z_target'][:t].isfinite().numpy(),a['valid'])
            prior=torch.from_numpy(a['adapted'])
            seconds=None
    else:
        prior_file=ROOT/'priors'/f'{name}_{t}.pt'
        saved=torch.load(prior_file,weights_only=True,map_location='cpu',mmap=True)
        assert saved['meta']['source']==r['source_sha256'] and saved['meta']['split']=='test'
        assert saved['meta']['weights']==hashlib.sha256((MID/'mid_v1/geometry_adapter.safetensors').read_bytes()).hexdigest()
        prior=saved['raw']
        seconds=saved['seconds']
    return d,prior,seconds


def decoder(file):
    net=HoleDecoder()
    net.load_state_dict(load_file(file))
    return net.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)


@torch.no_grad()
def heldout(net,d,k,prior,n):
    """Hide random supported patches from the RGB path only, leaving source conditioning fixed."""
    low=torch.rand((1,1,9,14),generator=torch.Generator().manual_seed(4427))
    height,width=d['src'].shape[1:3]
    patch=F.interpolate(low,size=(height,width),mode='bicubic',align_corners=False)<.26
    total=0
    raw=filled=geometry=0.
    for start in range(0,n,9):
        sl=slice(start,min(n,start+9))
        drops=torch.cat([patch.roll(2*i,3) for i in range(sl.start,sl.stop)])
        normal=prepare(d['src'][sl],d['uv'][sl],d['z_target'][sl],k,prior[sl])
        p=prepare(d['src'][sl],d['uv'][sl],d['z_target'][sl],k,prior[sl],drops)
        take=normal['valid'] & ~p['valid']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,_=net(p)
        total+=int(take.sum())
        def err(a):
            return float(((a-normal['known']).abs()*take).sum())*255/3
        raw+=err(p['proposals'][:,0])
        geometry+=err(p['geom'])
        filled+=err(pred)
    assert total>0
    return dict(count=total,render=raw/total,analytic=geometry/total,v2=filled/total)


@torch.no_grad()
def generate(r,t,net,warm,folder,hashes):
    name=f"{r['id']}_{t}"
    d,prior,seconds=inputs(r,t)
    k=r['K']
    torch.cuda.synchronize()
    then=time.monotonic()
    result=full_video(net,d,k,t,prior)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-then
    valid=d['z_target'][:t].isfinite().numpy()
    src=d['src'][:t].numpy()
    raw=prior.numpy()
    uv=d['uv'][:t].numpy()
    blend=compose(src,uv,valid,raw)
    result['v1']=blend
    result['hard']=np.where(valid[:,:,:,None],result['warp'],raw)
    result['raw']=raw
    result['valid']=valid
    result['source']=src
    meta=dict(id=r['id'],key=name,frames=t,domain=r['domain'],shape=list(src.shape),
              source_hash=hashlib.sha256(src.tobytes()).hexdigest(),digests=hashes,
              support=float(valid.mean()),render_s=seconds,decoder_s=elapsed,
              mean_render_weight=float(result['flash_weight'][:,:,:,0][~valid].mean()/255))
    assert np.array_equal(result['v2'][valid],result['warp'][valid])
    if r['domain']=='sim':
        # Compare retrained prior-free inference and removal of just the generated input.
        result['warm']=full_video(warm,d,k,t)['v2']
        result['ablated']=full_video(net,d,k,t)['v2']
        result['target']=d['target'][:t].numpy()
        result['occluded']=d['occluded'][:t].numpy()
    else:
        meta['hidden']=heldout(net,d,k,prior,t)
    if t==9 and r['id']=='avenue_0000':
        # Exclude label leakage and verify that the streaming overlap is correct.
        limited={key:d[key] for key in ('src','uv','z_target')}
        again=full_video(net,limited,k,t,prior,block=4)
        meta['chunk_max']=int(np.abs(result['v2'].astype('int16')-again['v2']).max())
        assert meta['chunk_max']<=3, meta['chunk_max']
    with (folder/f'{name}.tmp').open('wb') as f:
        np.savez(f,**result)
    (folder/f'{name}.tmp').replace(folder/f'{name}.npz')
    (folder/f'{name}.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(name,'input',round(meta['support'],3),'prior',seconds,'decoder',round(elapsed,3),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='holes')
    p.add_argument('--ready',action='store_true')
    p.add_argument('--redo',action='store_true')
    args=p.parse_args()
    root=ROOT/'runs'/args.run
    folder=root/'output'
    folder.mkdir(exist_ok=True)
    paths=[root/(name+'.safetensors') for name in ['render','warm']]
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    net,warm=map(decoder,paths)
    missing=[]
    for r,n in cases():
        key=f"{r['id']}_{n}"
        if not args.redo and (folder/f'{key}.json').exists() and (folder/f'{key}.npz').exists():
            prior_meta=json.loads((folder/f'{key}.json').read_text())
            if prior_meta['digests']==hashes:continue
        if args.ready and n!=9 and not (ROOT/'priors'/f'{key}.pt').exists():
            missing.append(key)
            continue
        generate(r,n,net,warm,folder,hashes)
    print('pending',missing)


if __name__=='__main__':main()

