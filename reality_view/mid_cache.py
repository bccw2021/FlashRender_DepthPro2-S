"""Cache the frozen Wan VAE/CLIP/UMT5 conditions. The reference branch never sees target RGB."""
import gc
import json
import time

import torch
from omegaconf import OmegaConf

from camera import OUT
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from inference import release_weight_cache

DIR=OUT.parent/'mid'
DT=torch.bfloat16
PROMPT="a view from the driver's seat of a car on a busy street"
STAGE="models/checkpoints/onpolicy_epoch_5.safetensors"
VAE="Wan2.1_VAE.pth"
T5="models_t5_umt5-xxl-enc-bf16.pth"
CLIP="models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
DIT="diffusion_pytorch_model*.safetensors"


def load_modules(patterns):
    cfg=OmegaConf.load("configs/base.yaml")
    cfg.eval.ckpt_path=STAGE
    cfg.blip_path="models/blip"
    release_weight_cache(cfg)
    def config(name):
        return ModelConfig(model_id=cfg.model_path,origin_file_pattern=name,skip_download=True,
                           offload_device="cpu")
    pipe=WanVideoPipeline.from_pretrained(torch_dtype=DT,device="cuda",redirect_common_files=False,
        model_configs=[config(p) for p in patterns], tokenizer_config=config("google/*"))
    release_weight_cache(cfg)
    return pipe.eval().requires_grad_(False)


def read_sample(rec):
    d=torch.load(DIR/'pairs'/f"{rec['id']}.pt",weights_only=True,map_location='cpu',mmap=True)
    assert d['meta']==rec
    return d


def save(obj,path):
    tmp=path.with_suffix(".partial")
    torch.save(obj,tmp)
    tmp.replace(path)


@torch.no_grad()
def cache():
    records=json.loads((DIR/'pairs.json').read_text())
    dest=DIR/'cached'
    dest.mkdir(exist_ok=True)
    pipe=load_modules([T5,CLIP,VAE])
    pipe.text_encoder.cuda()
    ctx=pipe.prompter.encode_prompt(PROMPT, positive=True,device='cuda').cpu()
    assert torch.isfinite(ctx).all()
    save(dict(prompt=PROMPT,context=ctx),dest/'context.pt')
    pipe.text_encoder.cpu()
    del pipe.prompter,pipe.text_encoder
    gc.collect()
    torch.cuda.empty_cache()
    pipe.vae.cuda()
    pipe.image_encoder.cuda()
    t0=time.monotonic()
    for i,rec in enumerate(records):
        data=read_sample(rec)
        path=dest/(rec['id']+'.pt')
        if path.exists() and torch.load(path,weights_only=True,map_location='cpu')['meta']==rec:
            continue
        videos=torch.stack([data['src'],data['target']]).permute(0,4,1,2,3).float()/127.5-1.
        img=pipe.image_encoder.encode_image([videos[:1,:,0].cuda()]).to(DT)
        # As in the repository's extraction pipeline, encode each independently.
        latents=pipe.vae.encode(videos.to(DT),device='cuda',tiled=False)
        assert latents.shape==(2,16,3,32,52)
        assert img.isfinite().all() and latents.isfinite().all()
        save(dict(meta=rec,clip_feature=img.cpu(),y=latents[:1].cpu(),goal=latents[1:].cpu()),path)
        if i%5==0:print(i,rec['id'],round(time.monotonic()-t0,1),flush=True)
    print('Cached',len(records),flush=True)


if __name__=="__main__":
    cache()
