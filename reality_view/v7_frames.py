"""Isolate DepthPro2-S temporal state for every camera and scene."""
from concurrent.futures import ThreadPoolExecutor
import time
import torch
import cv2
from v7_common import *
from v7_index import image
from v3_demo import depth_model,KVCache,autocast_for,to_normalized_tensor

cv2.setNumThreads(1)


@torch.inference_mode()
def main():
    model=depth_model()
    start=time.monotonic()
    count=0
    for scene in load('rigs'):
        for c,cam in enumerate(scene['cams']):
            path=ROOT/'frames'/f"{scene['name']}_{c}"
            files=[Path(str(path)+s) for s in ('_rgb.npy','_z.npy')]
            if all(x.exists() for x in files):continue
            cache=KVCache(16)
            rgb=[]
            depth=[]
            with ThreadPoolExecutor(max_workers=5) as pool:
                for frame in pool.map(lambda i:image(scene,c,i),range(len(cam['ts']))):
                    x=to_normalized_tensor(frame,torch.device('cuda'))[None]
                    with autocast_for(x.device,model.precision)():
                        taps,grid=model.encoder.encode(x,cache)
                    z=cam['K'][0]/(W*model.decode_frame(taps,grid)[0,0])
                    assert z.shape==(H,W)
                    rgb.append(frame)
                    depth.append(z.clamp(.5,180.).half())
            zs=torch.stack(depth).cpu().numpy()
            assert np.isfinite(zs).all()
            for name,a in zip(files,(np.stack(rgb),zs)):
                with name.with_suffix('.part').open('wb') as f:np.save(f,a)
                name.with_suffix('.part').replace(name)
            count+=len(depth)
            print(scene['name'],cam['channel'],count,round(time.monotonic()-start,1))
    print('complete')


if __name__=='__main__':main()
