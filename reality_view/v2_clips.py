"""Build 81-frame sequences with a single causal depth cache per sequence."""
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
import torch
from scipy.spatial.transform import Rotation
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.encoder import KVCache,autocast_for
from v2_data import ROOT, MID, W, H, project, camera, true_disoccluded
from mid_data import K, DATA, DELTA
from camera import FX,FY,CX,CY

N=81
times=np.arange(N)/20.


def load_road(path,full=False):
    base=path.parent/'global_pose'
    t,xyz,q=[np.load(base/f,allow_pickle=False)[:N].astype('float64')
             for f in ('frame_times','frame_positions','frame_orientations')]
    if len(t)!=N or not np.isfinite(xyz).all() or np.max(abs(t-t[0]-times))>.025:
        raise ValueError('timing')
    rot=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()[:,:,[1,2,0]]
    p=np.tile(np.eye(4),(N,1,1))
    p[:,:3,:3]=rot[0].T@rot
    p[:,:3,3]=(xyz-xyz[0])@rot[0]
    if p[-1,2,3]<8 or np.linalg.norm(p[-1,:3,3])>146:
        raise ValueError('travel')
    cap=cv2.VideoCapture(str(DATA/'city'/'input.mp4' if full else path))
    src=[]
    for i in range(N):
        ok,bgr=cap.read()
        if not ok:raise ValueError('decode')
        if not full:
            bgr=cv2.resize(bgr,(W,312),interpolation=cv2.INTER_AREA)[28:28+H]
        src.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(src),p,t-t[0]


def streams():
    old=json.loads((MID/'pairs.json').read_text())
    forbidden={r['group'] for r in old}
    root=Path(old[0]['video']).parents[3]
    candidates=sorted(p for p in root.glob('Chunk_*/*') if p.name not in forbidden and '|' in p.name)
    np.random.default_rng(910).shuffle(candidates)
    for folder in candidates:
        paths=sorted(folder.glob('*/video.hevc'))
        if not paths: continue
        try:
            load_road(paths[0])
        except (OSError,ValueError):continue
        fresh=paths[0]
        break
    else:raise RuntimeError('no separate trip available')
    for name in ['city','fresh','highway','night','city832']:
        path=fresh if name=='fresh' else Path((DATA/name.removesuffix('832')/'source.txt').read_text().strip())
        full=name=='city832'
        src,p,t=load_road(path,full)
        meta=dict(id=name,domain='road',split='test',frames=N,K=list((FX,FY,CX,CY) if full else K),
                  group=path.parents[1].name,video=str(path),height=1.5,pitch=10.)
        if name in ('city','night','highway'):
            assert hashlib.sha256(src[:9].tobytes()).hexdigest()==next(r['source_sha256'] for r in old if r['id']==name)
        yield meta,dict(src=src,src_pose=p,tgt_pose=p@DELTA,time=t)
    for seed in (50504,50507):
        r=dict(id=f'sim{seed}',domain='sim',split='test',seed=seed,group='long'+str(seed),
               height=1.5,pitch=10.,K=list(K),frames=N,speed=3.1)
        src,z=camera(r,0.,0.,times)
        tgt,d=camera(r,1.5,10.,times)
        p=np.tile(np.eye(4),(N,1,1))
        p[:,2,3]=times*r['speed']
        yield r,dict(src=src,target=tgt,src_pose=p,tgt_pose=p@DELTA,time=times,
                     occluded=true_disoccluded(r,z,d))


@torch.no_grad()
def main():
    folder=ROOT/'clips'
    folder.mkdir(exist_ok=True)
    model=DepthPro2.from_pretrained(str(Path.home()/'depth-pro-2/DepthPro2-S'),
                                    strict=True,precision=torch.bfloat16).cuda().eval()
    manifest=[]
    for rec,a in streams():
        rec['source_sha256']=hashlib.sha256(a['src'].tobytes()).hexdigest()
        manifest.append(rec)
        file=folder/(rec['id']+'.pt')
        if file.exists():
            assert torch.load(file,mmap=True,weights_only=True)['meta']==rec
            continue
        cache=KVCache(16)
        features,depth=[],[]
        for frame in a['src']:
            h,w=frame.shape[:2]
            x=to_normalized_tensor(frame,torch.device('cuda'))[None]
            with autocast_for(x.device,model.precision)():
                taps,grid=model.encoder.encode(x,cache)
            z=rec['K'][0]/(w*model.decode_frame(taps,grid)[0,0])
            features.append(torch.stack(taps).reshape(4,*grid,384).half().cpu())
            depth.append(z.cpu().numpy())
        z=np.stack(depth)
        uv,d=project(z,rec['K'])
        a.update(z=z,uv=uv,z_target=d)
        tensors={k:torch.from_numpy(v) for k,v in a.items()}
        tensors.update(taps=torch.stack(features,1),meta=rec)
        assert not torch.isnan(tensors['taps']).any()
        torch.save(tensors,file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
        print(file,rec['group'],list(tensors['taps'].shape),np.isfinite(d).mean())
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
