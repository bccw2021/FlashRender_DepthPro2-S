"""Full-resolution 9-frame held-out demo through the public FlashRender pipeline."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from camera import DATA, OUT, FX, H, W, cameras, pack
from mesh import render, warp

DIR=OUT.parent/"mid"
N=9


@torch.no_grad()
def extract(scene):
    from depth_pro_2 import DepthPro2
    from depth_pro_2.model import to_normalized_tensor
    from depth_pro_2.network.encoder import KVCache,autocast_for
    weights=Path.home()/"depth-pro-2/DepthPro2-S"
    model=DepthPro2.from_pretrained(str(weights),strict=True,precision=torch.bfloat16).cuda().eval()
    cap=cv2.VideoCapture(str(DATA/scene/"input.mp4"))
    frames,features,maps,depth,projected=[],[],[],[],[]
    cache=KVCache(16)
    for i in range(N):
        ok,frame=cap.read()
        assert ok and frame.shape==(H,W,3)
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        frames.append(rgb)
        x=to_normalized_tensor(rgb,torch.device('cuda'))[None]
        with autocast_for(x.device,model.precision)():
            taps,grid=model.encoder.encode(x,cache)
        z=(FX/(W*model.decode_frame(taps,grid)[0,0])).cpu().numpy()
        features.append(torch.stack(taps).reshape(4,30,52,384).half().cpu())
        uv,d=render(z,1.5,10.)
        target=warp(rgb,uv)
        target[~np.isfinite(d)]=127
        projected.append(target)
        maps.append(uv)
        depth.append(d)
    cap.release()
    data={k:torch.from_numpy(np.stack(seq)) for k,seq in
          [('src',frames),('uv',maps),('z_target',depth),('preview',projected)]}
    data['taps']=torch.stack(features,1)
    torch.save(data,DIR/f'{scene}_832.pt')
    print(scene, data['taps'].shape, 'full-resolution features ready')


@torch.no_grad()
def generate(args):
    from mid_model import load_model
    from mid_cache import PROMPT
    from flashrender_utils.model_utils import save_video
    scene=args.scene
    out=DIR/args.run/'full'
    out.mkdir(parents=True,exist_ok=True)
    pipe=load_model(live=True)
    weights=DIR/args.run/'best.pt'
    ck=torch.load(weights,weights_only=True,map_location='cpu')
    net=pipe.dit.geometry_adapter
    net.load_state_dict(ck['adapter'],strict=True)
    net.eval()
    d=torch.load(DIR/f'{scene}_832.pt',map_location='cpu',weights_only=True)
    src,tgt,rel,_=cameras(scene,1.5,10.)
    video=(d['src'].float().permute(3,0,1,2).unsqueeze(0)/127.5-1)
    cfg=dict(prompt=PROMPT,first_frame=video[:,:,0],cond_video=video,seed=0,
             traj=torch.from_numpy(pack(tgt[:N])).cuda(),traj_cond=torch.from_numpy(pack(src[:N])).cuda(),
             rel_poses=torch.from_numpy(rel[:N,:3].reshape(1,N,12)).float().cuda(),
             height=H,width=W,num_frames=N,num_inference_steps=4,inference_mode='any')
    residual=net(d['taps'].float().cuda().unsqueeze(1).unbind(0),d['uv'][None].cuda(),
                 d['z_target'][None].cuda())
    assert residual.shape==(1,4680,1536) and torch.isfinite(residual).all()
    images=dict(source=d['src'].numpy(),target=d['preview'].numpy(),valid=d['z_target'].isfinite().numpy())
    stats=dict(step=ck['step'],sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    for key,a in [('base',None),('adapted',residual)]:
        frames=pipe(**cfg,geo_residual=a)
        result=np.stack([np.asarray(f) for f in frames])
        assert result.shape==(N,H,W,3)
        images[key]=result
        stats[key]=float(np.abs(result.astype('float32')-images['target'])[images['valid']].mean())
        save_video(frames,str(out/f"{scene}_{key}.mp4"),20)
    assert not np.array_equal(images['base'],images['adapted'])
    np.savez_compressed(out/f"{scene}.npz",**images)
    (out/f'{scene}.json').write_text(json.dumps(stats,indent=2))
    print('Masked reprojection RGB MAE, not ground truth',stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['extract','render'])
    p.add_argument('--scene',choices=['city','night','highway'],default='city')
    p.add_argument('--run',default='mid_v1')
    args=p.parse_args()
    if args.action=='extract':
        extract(args.scene)
    else:
        generate(args)
