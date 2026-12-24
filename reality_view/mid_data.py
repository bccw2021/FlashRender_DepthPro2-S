"""Independent simulated cameras and masked real pseudo-targets. Source-only DepthPro features."""
import argparse
import ctypes as ct
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from camera import DATA, OUT, offset
from mesh import raster, warp

DIR = OUT.parent / "mid"
W, H, L = 416, 256, 9
UP, PITCH = 1.5, 10.0
K = (910*W/1164, 910*312/874, W/2, H/2)
STEPS = np.arange(L)/20
DELTA = offset(UP,PITCH)
cv2.setNumThreads(1)


def routes():
    """Split by entire recording session before taking windows, one clip per session."""
    tests = {s: Path((DATA/s/'source.txt').read_text().strip()) for s in ['city','night','highway']}
    for scene, video in tests.items():
        yield dict(id=scene, domain='road',split='test',video=str(video), group=video.parents[1].name)
    excluded = {p.parents[1].name for p in tests.values()}
    root = tests['city'].parents[3]
    rng = np.random.default_rng(728)
    trips = sorted(p for p in root.glob('Chunk_*/*') if '|' in p.name and p.name not in excluded)
    rng.shuffle(trips)
    n = 0
    for trip in trips:
        videos = sorted(trip.glob('*/video.hevc'))
        rng.shuffle(videos)
        for video in videos:
            if not (video.parent/'global_pose/frame_positions').exists():
                continue
            try:
                p, _ = real_poses(video)
            except (OSError,ValueError):
                continue
            if p[-1,2,3] < .7 or np.linalg.norm(p[-1,:3,3]) > 9:
                continue
            yield dict(id=f'road_{n:02}',domain='road',split='val' if n<4 else 'train',
                       video=str(video),group=trip.name)
            n += 1
            break
        if n==36:
            break
    assert n==36, n


def real_poses(video, n=L):
    base = video.parent/'global_pose'
    times, xyz, quat = [np.load(base/f,allow_pickle=False)[:n].astype(np.float64)
                         for f in ('frame_times','frame_positions','frame_orientations')]
    if len(times)!=n or np.max(abs(times-times[0]-np.arange(n)/20)) > .025:
        raise ValueError('Nonuniform timestamps')
    rot=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()[:,:,[1,2,0]]
    pose=np.tile(np.eye(4),(n,1,1))
    pose[:,:3,:3]=rot[0].T@rot
    pose[:,:3,3]=(xyz-xyz[0])@rot[0]
    return pose,times-times[0]


def real(sample, n=L):
    video = Path(sample['video'])
    poses,times = real_poses(video, n)
    cap = cv2.VideoCapture(str(video))
    frames=[]
    for _ in range(n):
        ok,b=cap.read()
        assert ok and b.shape==(874,1164,3), video
        frames.append(cv2.resize(b,(W,312),interpolation=cv2.INTER_AREA)[28:28+H,:,::-1])
    cap.release()
    return np.stack(frames),None,poses,times,K


def sim(sample, street):
    seed=sample['seed']
    rng=np.random.default_rng(seed)
    speed=float(rng.uniform(4.,14.))
    f=float(rng.uniform(288.,360.))
    poses=np.tile(np.eye(4),(L,1,1))
    poses[:,2,3]=speed*STEPS
    def sequence(up,pitch):
        video=np.empty((L,H,W,3),dtype=np.uint8)
        for i,t in enumerate(STEPS):
            street(W,H,f,seed,t,speed,up,math.radians(pitch),video[i])
        return video
    return sequence(0.,0.),sequence(UP,PITCH),poses,STEPS,(f,f,W/2,H/2)


@torch.no_grad()
def extract(model, src, k):
    from depth_pro_2.network.encoder import KVCache, autocast_for
    from depth_pro_2.model import to_normalized_tensor
    device=torch.device('cuda')
    # The cache is never shared between clips. Taps precede the DPT decoder.
    cache=KVCache(16)
    features,depth=[],[]
    for rgb in src:
        x=to_normalized_tensor(rgb,device)
        with autocast_for(device,model.precision)():
            taps,grid=model.encoder.encode(x[None],cache)
        assert grid==(16,26) and len(taps)==4
        z=k[0]/(W*model.decode_frame(taps,grid)[0,0])
        features.append(torch.stack(taps).reshape(4,16,26,384).half())
        depth.append(z)
    taps=torch.stack(features,dim=1).cpu()
    depth=torch.stack(depth).cpu().numpy()
    assert torch.isfinite(taps).all() and not np.isnan(depth).any()
    return taps,depth


def make_pair(sample, model, street):
    src,tgt,poses,times,k=real(sample) if sample['domain']=='road' else sim(sample,street)
    taps,z=extract(model,src,k)
    uv=np.full((L,H,W,2),-1.,np.float32)
    target_z=np.full((L,H,W),np.inf,np.float32)
    for i in range(L):
        raster(W,H,*k,UP,math.radians(PITCH),1.08,z[i],uv[i],target_z[i])
    mask=np.isfinite(target_z)
    if tgt is None:
        tgt=np.stack([warp(frame,xy) for frame,xy in zip(src,uv)])
        # Neutral fill for VAE context only, never a supervised pixel.
        tgt[~mask]=127
    sample['source_sha256']=hashlib.sha256(src.tobytes()).hexdigest()
    sample['target_sha256']=hashlib.sha256(tgt.tobytes()).hexdigest()
    sample['supervision']='independent_camera' if sample['domain']=='sim' else 'masked_reprojection'
    sample['support']=float(mask.mean())
    sample['K']=list(k)
    sample['height_m'],sample['pitch_deg']=UP,PITCH
    sample['shape']=list(src.shape)
    tensors=dict(src=src,target=tgt,uv=uv,z_target=target_z,src_pose=poses,tgt_pose=poses@DELTA,time=times)
    record={kk:torch.from_numpy(v) for kk,v in tensors.items()}
    record.update(taps=taps,meta=sample)
    path=DIR/'pairs'/(sample['id']+'.pt')
    torch.save(record,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    if sample['id'] in ('sim_000','sim_010','sim_020','city','night','highway','road_00'):
        cv2.imwrite(str(DIR/(sample['id']+'_pair.jpg')),np.concatenate([src[4],tgt[4]],1)[:,:,::-1])


def main():
    from depth_pro_2 import DepthPro2
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,default=Path.home()/'depth-pro-2/DepthPro2-S')
    args=parser.parse_args()
    model=DepthPro2.from_pretrained(str(args.weights),precision=torch.bfloat16,strict=True).to('cuda').eval()
    street=ct.CDLL(str(DIR/'streets.so')).street
    street.argtypes=[ct.c_int,ct.c_int,ct.c_float,ct.c_int]+[ct.c_float]*4+[np.ctypeslib.ndpointer('uint8',flags='C_CONTIGUOUS')]
    street.restype=None
    (DIR/'pairs').mkdir(parents=True, exist_ok=True)
    records=list(routes())
    for i in range(100):
        ident=f'sim_{i:03}'
        records.append(dict(id=ident,domain='sim',group=ident,seed=311+i,
                            split='test' if i<10 else ('val' if i<20 else 'train')))
    assert len({s['group'] for s in records})==len(records)
    for i,sample in enumerate(records):
        make_pair(sample,model,street)
        if i%5==0:print(i,sample['id'],round(sample['support'],3),flush=True)
    assert len({s['source_sha256'] for s in records})==len(records)
    (DIR/'pairs.json').write_text(json.dumps(records,indent=2))
    print('Complete', len(records))


if __name__=='__main__':
    main()
