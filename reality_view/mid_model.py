"""Shared Stage 3 training and inference path with frozen cached condition encoders."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from diffsynth.models import load_state_dict
from diffsynth.pipelines.wan_video_new import WanVideoUnit_FunCameraControl, WanVideoUnit_FunCamera_V2V
from flashrender_utils.model_utils import adjust_to_FlashRender
from mid_cache import CLIP, DIR, DIT, DT, STAGE, T5, VAE, load_modules, read_sample
from reality_view.adapter import GeometryAdapter, temporal_groups

H,W,T=256,416,9


def camera(c2w,k):
    fx,fy,cx,cy=k
    intr=torch.tensor([0,fx/W,fy/H,cx/W,cy/H,0,0]).expand(T,-1)
    return torch.cat((intr,c2w[:,:3].reshape(T,12).float()),1).unsqueeze(0).cuda()


def load_model(decoder=False, live=False):
    modules=[DIT,VAE,T5,CLIP] if live else ([DIT,VAE] if decoder else [DIT])
    pipe=load_modules(modules)
    cfg=OmegaConf.load('configs/base.yaml')
    dit=adjust_to_FlashRender(pipe.dit,cfg,training=False)
    state=load_state_dict(STAGE,torch_dtype=DT,device="cpu")
    state={k:v for k,v in state.items() if not k.startswith("alignment_loss.")}
    missing,extra=dit.load_state_dict(state,strict=False)
    assert not extra and not any("rel_pose" in k or "rope_phase" in k for k in missing)
    del state
    pipe.dit=dit.eval().requires_grad_(False).to(device='cuda',dtype=DT)
    if decoder or live:
        pipe.vae.cuda().eval().requires_grad_(False)
    pipe.dit.geometry_adapter=GeometryAdapter().cuda()
    pipe.scheduler.set_timesteps(4,shift=5.)
    if live:
        pipe.image_encoder.cuda()
        pipe.text_encoder.cuda()
    else:
        pipe.mid_context=torch.load(DIR/'cached/context.pt',weights_only=True)['context'].cuda()
    print("Frozen parameters",sum(p.numel() for p in pipe.dit.parameters() if not p.requires_grad),
          "trainable",sum(p.numel() for p in pipe.dit.parameters() if p.requires_grad), flush=True)
    return pipe


@torch.no_grad()
def conditions(pipe,rec):
    sample=read_sample(rec)
    cached=torch.load(DIR/'cached'/(rec['id']+'.pt'),weights_only=True,map_location='cpu')
    assert cached['meta']==rec
    src,tgt=sample['src_pose'],sample['tgt_pose']
    relative=(torch.linalg.inv(src)@tgt)[:,:3].reshape(1,T,12).float().cuda()
    # Reuse the actual FlashRender camera processors, avoiding a second VAE forward.
    class CameraOnly:
        vae=None
        dit=pipe.dit
        device=pipe.device
        torch_dtype=pipe.torch_dtype
    control=WanVideoUnit_FunCameraControl().process(CameraOnly,H,W,T,camera(tgt,rec['K']),
                                                   None,False,None,None)
    control.update(WanVideoUnit_FunCamera_V2V().process(CameraOnly,H,W,T,camera(src,rec['K']),relative))
    control.update(y=cached['y'].cuda(),clip_feature=cached['clip_feature'].cuda(),context=pipe.mid_context)
    taps=sample['taps'].cuda().float().unsqueeze(1).unbind(0)
    geo=(taps,sample['uv'].unsqueeze(0).cuda(),sample['z_target'].unsqueeze(0).cuda())
    # Targets and supervision masks are not inputs to the generator.
    weights=torch.ones((1,1,3,H//8,W//8),device='cuda')
    if rec['domain']=='road':
        # Discard latent cells near holes and groups that contain an unsupported frame.
        valid=geo[2].isfinite().float().reshape(T,1,H,W)
        pooled=1-F.max_pool2d(1-valid,16,8,4)
        groups=temporal_groups(pooled.permute(0,2,3,1).unsqueeze(0))
        weights=(groups==1).permute(0,4,1,2,3).float()
        assert weights.sum()>0
    return control,geo,cached['goal'].cuda().float(),weights


def rollout(pipe, control, residual, seed, grad_steps=4, checkpoint_blocks=False):
    """Same four flow-map updates and CPU Gaussian noise as the original any-mode."""
    z=pipe.generate_noise(control['y'].shape,seed=seed,rand_device='cpu')
    schedule=pipe.scheduler.timesteps
    assert len(schedule)==4
    for i,t in enumerate(schedule):
        target=schedule[i+1] if i+1<len(schedule) else torch.zeros_like(t)
        grad=torch.is_grad_enabled() and i>=len(schedule)-grad_steps
        with torch.set_grad_enabled(grad), torch.autocast("cuda",dtype=DT):
            v=pipe.model_fn(dit=pipe.dit,latents=z,timestep=t.view(1).cuda(),
                            timestep_r=target.view(1).cuda(),geo_residual=residual,
                            use_gradient_checkpointing=grad and checkpoint_blocks,**control)[0]
        z=pipe.scheduler.step(v,t,z)
    return z


def loss_fn(z,goal,w):
    return ((z.float()-goal).square()*w).sum()/(w.sum()*goal.size(1))


def records():
    data=json.loads((DIR/'pairs.json').read_text())
    assert len({r['group'] for r in data})==len(data)
    assert len({r['source_sha256'] for r in data})==len(data)
    return data

