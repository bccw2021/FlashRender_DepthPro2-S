"""Read comma2k19 video + poses. No target, CLIP or pre-rendered RGB required."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from depth_pro_2 import DepthPro2
from mid_data import W,H,real,extract,raster,UP,PITCH,DELTA
from v12_vision import ROOT,OUT,dataset


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path,default=Path.home()/'depth-pro-2/DepthPro2-S')
    ap.add_argument('--video',type=Path,help='comma2k19 segment video.hevc with sibling global_pose/')
    ap.add_argument('--frames',type=int,default=81)
    args=ap.parse_args()
    n=args.frames
    if not 5<=n<=81 or (n-1)%4:ap.error('expected 4k+1 frames, 5 to 81')
    default=args.video is None
    if default and n!=81:
        ap.error('The fresh report uses 81 frames. For another length pass --video.')
    key='fresh' if default else 'custom'
    if default:
        ref=next(r for r in json.loads((ROOT/'mid_v2/clips/manifest.json').read_text()) if r['id']==key)
        assert ref['group'] not in {r['group'] for r in dataset()}
        args.video=Path(ref['video'])
    src,_,p,t,k=real(dict(video=str(args.video)),n)
    digest=hashlib.sha256(src.tobytes()).hexdigest()
    if default and n==81: assert digest==ref['source_sha256']
    model=DepthPro2.from_pretrained(str(args.weights),precision=torch.bfloat16,strict=True).cuda().eval()
    start=time.monotonic()
    taps,depth=extract(model,src,k)
    enc=time.monotonic()-start
    uv=np.full((n,H,W,2),-1.,np.float32)
    zt=np.full((n,H,W),np.inf,np.float32)
    for i,z in enumerate(depth):
        raster(W,H,*k,UP,math.radians(PITCH),1.08,z,uv[i],zt[i])
    meta=dict(id=key,video=str(args.video),group=args.video.parents[1].name,frames=n,
              K=k,source_sha256=digest,height_m=UP,pitch_deg=PITCH,encoder_decoder_seconds=enc,
              extraction_seconds=time.monotonic()-start,support=float(np.isfinite(zt).mean()))
    data=dict(src=src,src_pose=p,tgt_pose=p@DELTA,time=t,uv=uv,z_target=zt)
    data={k:torch.from_numpy(v) for k,v in data.items()}
    path=OUT/(key+'.pt')
    torch.save(dict(data,meta=meta,taps=taps),path.with_suffix('.partial'))
    path.with_suffix('.partial').replace(path)
    print(meta, list(taps.shape))


if __name__=='__main__':main()
