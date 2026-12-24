"""Frame-at-a-time +1.5m renderer. The input pose maps OpenCV camera to world, in meters."""
import argparse
from collections import deque
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.encoder import KVCache,autocast_for
from camera import DATA,FX,FY,CX,CY,cameras
from mesh import raster
from v3_geometry import prepare,LAGS
from v3_model import ROOT,model,byte


def depth_model():
    return DepthPro2.from_pretrained(str(Path.home()/'depth-pro-2/DepthPro2-S'),
                                     strict=True,precision=torch.bfloat16).cuda().eval()


def city(full):
    video=DATA/'city'/'input.mp4' if full else Path((DATA/'city'/'source.txt').read_text().strip())
    k=(FX,FY,CX,CY) if full else (910*416/1164,910*312/874,208.,128.)
    return video,cameras('city',1.5,10.)[0],k


def frames(video,n,small=False):
    reader=cv2.VideoCapture(str(video))
    try:
        for i in range(n):
            ok,bgr=reader.read()
            if not ok:raise ValueError(f'Decode failed at {i}/{n}')
            if small:bgr=cv2.resize(bgr,(416,312),interpolation=cv2.INTER_AREA)[28:284]
            h,w=bgr.shape[:2]
            if h%16 or w%16:raise ValueError('Width and height must be multiples of 16')
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:reader.release()


class Stream:
    project=staticmethod(raster)

    def __init__(self,depth,net,k):
        self.depth,self.net,self.k=depth,net,k
        self.cache=KVCache(16)
        self.history=deque(maxlen=max(LAGS))
        self.cost=[]

    @torch.inference_mode()
    def step(self,rgb,c2w):
        start=time.perf_counter()
        h,w=rgb.shape[:2]
        x=to_normalized_tensor(rgb,torch.device('cuda'))[None]
        with autocast_for(x.device,self.depth.precision)():
            taps,grid=self.depth.encoder.encode(x,self.cache)
        z=(self.k[0]/(w*self.depth.decode_frame(taps,grid)[0,0])).float().cpu().contiguous().numpy()
        after_depth=time.perf_counter()
        uv=np.full((h,w,2),-1.,'float32')
        zt=np.full((h,w),np.inf,'float32')
        self.project(w,h,*self.k,1.5,np.deg2rad(10.),1.08,z,uv,zt)
        after_mesh=time.perf_counter()
        inputs=(torch.from_numpy(a)[None] for a in (rgb,z,uv,zt,c2w))
        out=self.complete(inputs)
        end=time.perf_counter()
        self.cost.append((after_depth-start,after_mesh-after_depth,end-after_mesh))
        return out


    def complete(self,inputs):
        cond=prepare(*inputs,self.k,memory=self.history)
        return byte(self.net(cond))[0].numpy()


def export(video,poses,k,path,depth,net,small=False,renderer=Stream):
    stream=renderer(depth,net,k)
    path.parent.mkdir(exist_ok=True,parents=True)
    proc=None
    try:
        for i,rgb in enumerate(frames(video,len(poses),small)):
            frame=stream.step(rgb,poses[i])
            if proc is None:
                h,w=rgb.shape[:2]
                proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-s',f'{w}x{h}',
                                      '-pix_fmt','rgb24','-r','20','-i','pipe:0','-c:v','libx264',
                                      '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                                      stdin=subprocess.PIPE)
            proc.stdin.write(frame.tobytes())
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    print(path,len(poses),'frames','compute seconds',np.sum(stream.cost))


def main(folder=ROOT,renderer=Stream):
    p=argparse.ArgumentParser()
    p.add_argument('--video',type=Path,help='20 fps RGB video in a calibrated crop')
    p.add_argument('--poses',type=Path,help='[T,4,4] local camera-to-world OpenCV, meters, .npy')
    p.add_argument('--intrinsics',type=float,nargs=4,metavar=('FX','FY','CX','CY'))
    p.add_argument('--output',type=Path,default=folder/'demo.mp4')
    if renderer is Stream:p.add_argument('--stage',choices=['control','distill','control_last','distill_last'],default='distill_last')
    a=p.parse_args()
    if any(v is not None for v in (a.video,a.poses,a.intrinsics)):
        if not (a.video and a.poses and a.intrinsics):p.error('Specify video, poses and intrinsics together')
        v,poses,k=a.video,np.load(a.poses,allow_pickle=False).astype('float64'),a.intrinsics
        if (poses.ndim!=3 or poses.shape[1:]!=(4,4) or not len(poses) or not np.isfinite(poses).all()
                or not np.allclose(poses[:,3],[0,0,0,1]) or not np.isfinite(k).all() or min(k[:2])<=0):
            p.error('Invalid calibration or poses')
        poses[:,:3,3]-=poses[0,:3,3].copy()
    else:v,poses,k=city(True)
    if v.resolve()==a.output.resolve():p.error('The output would overwrite the input')
    net=model(a.stage) if renderer is Stream else renderer.models()
    export(v,poses,k,a.output,depth_model(),net,renderer=renderer)


if __name__=='__main__':main()

