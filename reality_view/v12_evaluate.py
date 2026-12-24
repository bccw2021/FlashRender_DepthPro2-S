"""Matched ablations on untouched V1 test clips. All outputs are raw VAE decodes."""
import argparse
import json
import time
import numpy as np
import torch
from mid_cache import read_sample,STAGE
from mid_model import records,conditions,rollout,loss_fn
from v12_train import load_frozen,trained,V1
from v12_vision import MID,OUT,WEIGHTS,sha,save
from v12_render import render


@torch.no_grad()
def evaluate():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    data=[r for r in records() if r['split']=='test']
    assert len(data)==13
    tr=json.loads((OUT/'train.json').read_text())
    assert len(tr['steps'])==len(tr['train']) and tr['manifest']==sha(MID/'pairs.json')
    assert tr['sha256']==sha(WEIGHTS/'blocks.safetensors') and tr['geo']==sha(V1)
    assert tr['vision']==sha(WEIGHTS/'vision.safetensors')
    cfg=dict(clip='cached teacher for controls only',prompt='cached UMT5',seed=0,nfe=4,
             stage=STAGE,vision=tr['vision'],blocks=tr['sha256'],geo=tr['geo'],step=tr['best']['step'])
    if args.resume:
        assert json.loads((OUT/'eval/config.json').read_text())==cfg
    save('eval/config',cfg)
    pipe,img=load_frozen(decoder=True)
    net=trained()
    for r in data:
        t0=time.monotonic()
        name=r['id']
        path=OUT/'eval'/(name+'.npz')
        log=path.with_suffix('.json')
        previous={}
        if args.resume and log.exists() and path.exists():
            previous=json.loads(log.read_text())
            assert previous['blocks']==cfg['blocks'] and previous['vision']==cfg['vision']
        c,g,goal,w=conditions(pipe,r)
        res=pipe.dit.geometry_adapter(*g)
        blocks=net(*g)
        displaced=net([x.roll(13,dims=3) for x in g[0]],*g[1:])
        clip=c.pop('clip_feature')
        tokens=img(g[0]).to(clip)
        assert tokens.shape==clip.shape==(1,257,1280) and not torch.equal(tokens,clip)
        assert all(a.shape==res.shape==(1,1248,1536) for a in blocks.values())
        cases={'base':(clip,None,None),'image':(tokens,None,None),
               'v1':(clip,res,None),'swap':(tokens,res,None),
               'fuse':(clip,res,blocks),'mean':(img.prior.to(clip),res,blocks),
               'shift':(tokens,res,displaced),'full':(tokens,res,blocks)}
        arrays,losses={},{}
        if previous:
            with np.load(path) as f:
                for k in previous['latent']:
                    if k in cases and k in f.files:
                        frame=f[k]
                        if frame.shape==(9,256,416,3) and frame.dtype==np.uint8:
                            arrays[k]=frame
                            losses[k]=previous['latent'][k]
        print(name, 'pending', sorted(set(cases)-set(arrays)))
        for key,(visual,geo,deep) in cases.items():
            if key in arrays: continue
            z=rollout(pipe,dict(c,clip_feature=visual,uve_blocks=deep),geo,0)
            losses[key]=float(loss_fn(z,goal,w))
            dec=pipe.vae.decode(z,device='cuda',tiled=False)
            assert torch.isfinite(dec).all()
            arrays[key]=np.stack([np.asarray(im) for im in pipe.vae_output_to_video(dec)])
        info=dict(id=name,domain=r['domain'],latent=losses,blocks=cfg['blocks'],vision=cfg['vision'],
                  rms={i:float(x.square().mean().sqrt()) for i,x in blocks.items()})
        if name in ('city','sim_000'):
            with np.load(MID/'mid_v1/eval'/(name+'.npz')) as old:
                info['v1_replay_mae']={k:float(np.abs(arrays[k].astype(float)-old[v]).mean())
                                      for k,v in [('base','base'),('v1','adapted')]}
            d=read_sample(r)
            src={k:d[k] for k in ('src','taps','uv','z_target','meta','src_pose','tgt_pose')}
            live=render(pipe,img,net,src)
            info['public_api_mae']=float(np.abs(live.astype(float)-arrays['full']).mean())
            info['public_api_exact']=bool(np.array_equal(live,arrays['full']))
        tmp=path.with_suffix('.partial.npz')
        np.savez(tmp,**arrays)
        tmp.replace(path)
        info['seconds']=round(previous.get('seconds',0)+time.monotonic()-t0,3)
        print(info)
        save('eval/'+name,info)
    print('complete',len(data))


if __name__=='__main__':evaluate()
