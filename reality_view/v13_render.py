"""Full-window and causal chunked generation on the same independent comma2k19 trip."""
import argparse
import time
import numpy as np
import torch
from mid_report import encode_mp4
from camera import offset
from v12_vision import OUT as OLD,ROOT,read
from v13_pairs import OUT,load,save,sha_rgb,project,VIEWS
from v13_model import models,restore,prepare,compose,sample,encode,decode,as_rgb
from v13_evaluate import check_links


def window(d,start,n):
    part={k:d[k][start:start+n] for k in ('src','src_pose','tgt_pose','uv','z_target')}
    part.update(taps=d['taps'][:,start:start+n],meta=d['meta'])
    return part


def diff(x,y):
    return float(np.abs(x.astype(np.float32)-y).mean())


@torch.no_grad()
def city_views(bundle,net):
    """Use one cached DepthPro2-S pass for all five poses. No target RGB."""
    clip=read(ROOT/'mid_v2/clips/city.pt')
    d=window(clip,0,9)
    ref=next(r for r in load('pairs') if r['id']=='city')
    assert sha_rgb(d['src'].numpy())==ref['source_sha256']
    depth=clip['z'][:9].numpy()
    images={'source':d['src'].numpy()}
    for label,(up,pitch) in VIEWS.items():
        uv,z=project(depth,ref['K'],up,pitch)
        if label=='mid':
            assert np.array_equal(uv,clip['uv'][:9].numpy())
            assert np.array_equal(z,clip['z_target'][:9].numpy())
        d.update(uv=torch.from_numpy(uv),z_target=torch.from_numpy(z),
                 tgt_pose=d['src_pose']@torch.from_numpy(offset(up,pitch)))
        rgb,_=rollout(bundle[0],prepare(bundle,d),net,4,0)
        if label=='mid':
            with np.load(OUT/'eval/city.npz') as old:
                assert np.array_equal(old['v13'],rgb)
        images[label]=rgb
        print('city',label)
    np.savez(OUT/'city_views.npz',**images)


@torch.no_grad()
def rollout(pipe,inputs,net,steps,seed,prev=None):
    c,res,_=compose(inputs,net)
    prior=None
    if prev is not None:
        # Re-encode only the previous generated RGB, never a reference.
        prior=encode(pipe,torch.from_numpy(prev[-1:].copy())).expand_as(c['y'])
    torch.cuda.synchronize()
    t0=time.monotonic()
    z=sample(pipe,c,res,seed,steps,prior=prior,strength=.45)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-t0
    if prior is not None:assert abs(float(pipe.scheduler.sigmas[0])-.8035714)<1e-5
    raw=decode(pipe,z)
    assert torch.isfinite(raw).all()
    rgb=as_rgb(pipe,raw)
    pipe.vae.model.clear_cache()
    return rgb,elapsed


@torch.no_grad()
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',choices=['fresh','custom'],default='fresh')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    key=args.scene
    cfg=check_links()
    d=read(OLD/(key+'.pt'))
    assert set(d)=={'src','src_pose','tgt_pose','taps','time','meta','uv','z_target'}
    meta=d['meta']
    assert sha_rgb(d['src'].numpy())==meta['source_sha256']
    n=len(d['src'])
    if key=='fresh':
        assert n==81 and meta['group'] not in {r['group'] for r in load('pairs')}
    bundle=models()
    pipe=bundle[0]
    teacher,student=restore('motion'),restore('single')
    info=dict(config=cfg,frames=n,group=meta['group'],source=meta['source_sha256'],full={},
              chunks={},clip_loaded=pipe.image_encoder is not None,t5_loaded=pipe.text_encoder is not None)
    if args.resume:
        old=load(key)
        assert old['config']==cfg and old['source']==info['source']
        info['full']=old['full']
    inputs=prepare(bundle,d)
    for label,model,steps in [('v13',teacher,4),('student',student,1)]:
        name=key+'_'+label
        if label in info['full'] and (OUT/(name+'.npy')).exists() and (OUT/'media'/(name+'.mp4')).exists():continue
        t0=time.monotonic()
        rgb,seconds=rollout(pipe,inputs,model,steps,0)
        assert rgb.shape==d['src'].shape
        info['full'][label]=dict(steps=steps,denoise_seconds=seconds,
                                 total_after_prepare=time.monotonic()-t0,digest=sha_rgb(rgb))
        np.save(OUT/(name+'.npy'),rgb)
        encode_mp4(OUT/'media'/(name+'.mp4'),rgb,20)
        save(key,info)
        print(name,info['full'][label])
    del inputs
    torch.cuda.empty_cache()
    if n>=17 and (n-1)%8==0:
        outputs={'cold':[],'warm':[]}
        overlap={k:[] for k in outputs}
        t0=time.monotonic()
        for start in range(0,n-1,8):
            inputs=prepare(bundle,window(d,start,9))
            for mode in outputs:
                prev=outputs[mode][-1] if start else None
                if mode=='warm' and not start:
                    rgb=outputs['cold'][0].copy()
                else:
                    rgb,_=rollout(pipe,inputs,student,1,start//8,prev if mode=='warm' else None)
                if start:overlap[mode].append(diff(prev[-1],rgb[0]))
                outputs[mode].append(rgb)
            print('chunk',start)
        for mode,parts in outputs.items():
            video=np.concatenate([parts[0]]+[x[1:] for x in parts[1:]])
            assert len(video)==n
            seams=np.arange(8,n-1,8)
            adjacent=np.abs(np.diff(video.astype(np.float32),axis=0)).mean((1,2,3))
            interior=np.delete(adjacent,seams)
            info['chunks'][mode]=dict(overlap_mae=overlap[mode],overlap_mean=float(np.mean(overlap[mode])),
                                      boundary_mae=float(adjacent[seams].mean()),interior_mae=float(interior.mean()),
                                      digest=sha_rgb(video))
            np.save(OUT/(key+'_'+mode+'.npy'),video)
            encode_mp4(OUT/'media'/(key+'_'+mode+'.mp4'),video,20)
        info['chunk_seconds_both']=time.monotonic()-t0
    info['peak_GiB']=torch.cuda.max_memory_allocated()/2**30
    save(key,info)
    if key=='fresh':city_views(bundle,teacher)
    print('complete',info)


if __name__=='__main__':run()
