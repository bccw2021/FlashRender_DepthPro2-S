"""Source-only V13 conditions, shared four-step and one-step forward paths."""
import time
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new import WanVideoUnit_FunCameraControl, WanVideoUnit_FunCamera_V2V
from mid_cache import DT,save as save_tensor
from reality_view.adapter import project_to_target,temporal_groups
from v12_render import pack
from v12_train import load_frozen,trained
from v12_vision import read,MID
from v13_pairs import OUT,source


class MotionAdapter(nn.Module):
    """Fuse target-aligned appearance, causal changes and explicit camera offsets."""
    indices=(5,15,25)

    def __init__(self):
        super().__init__()
        self.reduce=nn.Sequential(nn.Linear(1536,64),nn.LayerNorm(64),nn.SiLU())
        self.merge=nn.Sequential(nn.Linear(64*2+2+2,128),nn.SiLU(),nn.LayerNorm(128))
        self.rgb=nn.Linear(128,3)
        self.heads=nn.ModuleList(nn.Linear(128,1536,bias=False) for _ in self.indices)
        for head in self.heads: nn.init.zeros_(head.weight)

    def forward(self,taps,uv,z,pose,shift=False,static=False):
        b,t,h,w,_=taps[0].shape
        f=self.reduce(torch.cat([F.layer_norm(x.float(),(384,)) for x in taps],-1))
        if shift: f=f.roll(w//2,dims=3)
        a=project_to_target(f.reshape(b*t,h,w,64).permute(0,3,1,2),uv,z)
        delta=torch.diff(a[...,:64],dim=1,prepend=a[:,:1,...,:64])
        if static:delta=torch.zeros_like(delta)
        offset=pose[:,:,None,None].expand(-1,-1,h,w,2)
        feat=self.merge(torch.cat([a,delta,offset],-1))
        pooled=temporal_groups(feat).flatten(1,3)
        return {i:.25*head(pooled).tanh() for i,head in zip(self.indices,self.heads)},self.rgb(feat)


def restore(name):
    net=MotionAdapter()
    net.load_state_dict(load_file(OUT/'weights'/(name+'.safetensors')))
    return net.cuda().eval().requires_grad_(False)


def models():
    pipe,img=load_frozen(decoder=True)
    return pipe,img,trained()


@torch.no_grad()
def encode(pipe,frames):
    video=frames.permute(3,0,1,2)[None].float()/127.5-1
    return pipe.vae.encode(video.to(DT),device='cuda',tiled=False)


@torch.no_grad()
def prepare(models,d,y=None):
    """No RGB reference, supervision or target depth used here."""
    pipe,img,v12=models
    src=d['src']
    n,h,w,_=src.shape
    a,b=d['src_pose'],d['tgt_pose']
    k=d['meta']['K']
    rel=(torch.linalg.inv(a)@b)[:,:3].float().cuda()
    pose=torch.stack((-rel[:,1,3]-1.5,(torch.rad2deg(torch.atan2(rel[:,1,2],rel[:,1,1]))-10.)/5),-1)
    class CameraOnly:
        vae=None
        dit=pipe.dit
        device=pipe.device
        torch_dtype=pipe.torch_dtype
    c=WanVideoUnit_FunCameraControl().process(CameraOnly,h,w,n,pack(b,k,h,w),None,False,None,None)
    c.update(WanVideoUnit_FunCamera_V2V().process(CameraOnly,h,w,n,pack(a,k,h,w),rel.reshape(1,n,12)))
    taps=d['taps'].float().cuda().unsqueeze(1).unbind(0)
    g=(taps,d['uv'][None].cuda(),d['z_target'][None].cuda())
    c.update(clip_feature=img(taps).to(DT),context=pipe.mid_context,y=encode(pipe,src) if y is None else y.cuda())
    return c,pipe.dit.geometry_adapter(*g),v12(*g),(*g,pose[None])


@torch.no_grad()
def example(models,r,supervised=True):
    d=source(r)
    pipe=models[0]
    if 'view' in r:
        path=OUT/'latent'/(r['group']+'.pt')
        if not path.exists() or read(path)['digest']!=r['source_sha256']:
            save_tensor(dict(y=encode(pipe,d['src']).cpu(),digest=r['source_sha256']),path)
        y=read(path)['y']
        if supervised:
            path=OUT/'latent'/(r['id']+'.pt')
            if not path.exists() or read(path)['digest']!=r['target_sha256']:
                save_tensor(dict(goal=encode(pipe,d['target']).cpu(),digest=r['target_sha256']),path)
            goal=read(path)['goal']
    else:
        cache=read(MID/'cached'/(r['id']+'.pt'))
        assert cache['meta']==r
        y=cache['y']
        if supervised:goal=cache['goal']
    cond=prepare(models,d,y)
    if not supervised:return cond
    assert r['split']!='test'
    vis=(d['visible'] if 'visible' in d else d['z_target'].isfinite()).cuda()
    valid=vis.float()[:,None]
    target=d['target'].permute(3,0,1,2)[None].cuda().float()/127.5-1
    latent_w=torch.ones_like(goal[:,:1],device='cuda',dtype=torch.float32)
    if r['domain']=='road':
        pooled=1-F.max_pool2d(1-valid,16,8,4)
        latent_w=(temporal_groups(pooled.permute(0,2,3,1)[None])==1).permute(0,4,1,2,3).float()
    assert latent_w.sum()>0
    return cond,(goal.cuda().float(),latent_w,target,vis[None,None].float())


def compose(cond,net,**opts):
    c,res,base,inputs=cond
    if net is None:return dict(c,uve_blocks=base),res,None
    add,rgb=net(*inputs,**opts)
    return dict(c,uve_blocks={k:v+add[k] for k,v in base.items()}),res,rgb


def sample(pipe,c,res,seed,steps=4,prior=None,strength=.8):
    """AnyFlow endpoint updates. A warm start uses only a previous prediction."""
    pipe.scheduler.set_timesteps(steps,shift=5.,denoising_strength=strength if prior is not None else 1.)
    z=pipe.generate_noise(c['y'].shape,seed=seed,rand_device='cpu')
    if prior is not None:
        sigma=pipe.scheduler.sigmas[0].to(z)
        z=(1-sigma)*prior.to(z)+sigma*z
    ts=pipe.scheduler.timesteps
    for i,t in enumerate(ts):
        end=ts[i+1] if i+1<len(ts) else torch.zeros_like(t)
        with torch.autocast('cuda',dtype=DT):
            v=pipe.model_fn(dit=pipe.dit,latents=z,timestep=t.view(1).cuda(),
                            timestep_r=end.view(1).cuda(),geo_residual=res,**c)[0]
        z=pipe.scheduler.step(v,t,z)
    return z


def decode(pipe,z):
    return pipe.vae.model.decode(z.to(DT),pipe.vae.scale).float().clamp(-1,1)


def as_rgb(pipe,video):
    import numpy as np
    return np.stack([np.asarray(im) for im in pipe.vae_output_to_video(video)])
