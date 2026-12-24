"""Run the public FlashRender pipeline with source-only UVE and cached prompt."""
import argparse
import time
import numpy as np
import torch
from mid_cache import PROMPT
from v12_train import load_frozen,trained
from v12_vision import read,save,sha,OUT,MID,WEIGHTS


def pack(pose,k,h,w):
    fx,fy,cx,cy=k
    intr=torch.tensor([0,fx/w,fy/h,cx/w,cy/h,0,0]).expand(len(pose),-1)
    return torch.cat([intr,pose[:,:3].flatten(1)],1).unsqueeze(0).float().cuda()


@torch.no_grad()
def render(pipe,img,net,data):
    # This path never reads a CLIP cache, supervised target or reference rendering.
    src=data['src']
    n,h,w,_=src.shape
    assert (n-1)%4==0 and h%16==w%16==0
    k=data['meta']['K']
    a,b=data['src_pose'],data['tgt_pose']
    rel=(torch.linalg.inv(a)@b)[:,:3].flatten(1).unsqueeze(0)
    taps=data['taps'].cuda().float().unsqueeze(1).unbind(0)
    geo=(taps,data['uv'][None].cuda(),data['z_target'][None].cuda())
    visual=img(taps)
    residual=pipe.dit.geometry_adapter(*geo)
    blocks=net(*geo)
    assert all(x.shape==(1,(1+(n-1)//4)*(h//16)*(w//16),1536) and torch.isfinite(x).all()
               for x in [residual,*blocks.values()])
    assert visual.shape==(1,257,1280) and torch.isfinite(visual).all()
    video=src.permute(3,0,1,2).float().unsqueeze(0)/127.5-1
    frames=pipe(prompt=PROMPT,prompt_context=pipe.mid_context,uve_image_tokens=visual,
                cond_video=video,seed=0,geo_residual=residual,uve_blocks=blocks,
                traj=pack(b,k,h,w),traj_cond=pack(a,k,h,w),rel_poses=rel.float().cuda(),
                height=h,width=w,num_frames=n,num_inference_steps=4,inference_mode='any',
                progress_bar_cmd=lambda x:x)
    result=np.stack([np.asarray(im) for im in frames])
    assert result.shape==tuple(src.shape)
    return result


def main():
    from mid_report import encode_mp4
    ap=argparse.ArgumentParser()
    ap.add_argument('--scene',choices=['fresh','custom'],default='fresh')
    key=ap.parse_args().scene
    data=read(OUT/(key+'.pt'))
    assert set(data)=={'src','src_pose','tgt_pose','taps','time','meta','uv','z_target'}
    assert read(MID/'cached/context.pt')['prompt']==PROMPT
    pipe,img=load_frozen(decoder=True)
    net=trained()
    torch.cuda.synchronize()
    start=time.monotonic()
    rgb=render(pipe,img,net,data)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    config=dict(**data['meta'],clip_loaded=pipe.image_encoder is not None,
                t5_loaded=pipe.text_encoder is not None,prompt=PROMPT,seed=0,steps=4,
                blocks=sha(WEIGHTS/'blocks.safetensors'),vision=sha(WEIGHTS/'vision.safetensors'),
                render_seconds=seconds,GiB=torch.cuda.max_memory_allocated()/2**30)
    np.save(OUT/(key+'.npy'),rgb)
    encode_mp4(OUT/'media'/(key+'.mp4'),rgb,20)
    save(key,config)
    print(config)


if __name__=='__main__':main()
