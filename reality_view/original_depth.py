"""Controlled add-on to the original FlashRender inference pipeline, 81-frame comma2k19."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from camera import DATA, W, H, N, FX, FY, CX, CY, cameras, pack

ROOT = DATA.parent / 'original_depth'
DP2 = Path.home() / 'depth-pro-2/DepthPro2-S'
ADAPTER = DATA.parent / 'mid/mid_v1/geometry_adapter.safetensors'


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def config(scene):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load('configs/base.yaml')
    cfg.blip_path = 'models/blip'
    cfg.eval.video_path = str(DATA / 'clips' / (scene + '.mp4'))
    cfg.eval.cam_type = cfg.eval.cam_speed = 1
    return cfg


def write_info(file, info):
    file.write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print(file, info, flush=True)


@torch.no_grad()
def prepare(scene, out):
    from inference import load_video_with_captions, release_weight_cache
    cfg = config(scene)
    release_weight_cache(cfg)
    data, count, fps = load_video_with_captions(cfg, DATA / scene)
    assert count == N and fps == 20 and data['text']
    assert data['cond_video'].shape == (1, 3, N, H, W)
    assert not any(x.is_cuda for x in data.values() if torch.is_tensor(x))
    torch.save(data, out / 'input.pt')
    src = data['cond_video'][0].permute(1, 2, 3, 0)
    rgb = ((src + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    np.save(out / 'source.npy', rgb)
    write_info(out / 'input.json', dict(scene=scene, prompt=data['text'], frames=N, fps=fps,
        source_sha256=digest(cfg.eval.video_path), tensor_sha256=digest(out/'input.pt'),
        rgb_sha256=digest(out/'source.npy'), stage_sha256=digest(cfg.eval.ckpt_path)))
    release_weight_cache(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job', choices=['prepare','features','render','compare','page'])
    ap.add_argument('--scene', choices=['city','night','highway'], default='city')
    ap.add_argument('--view', choices=['high','cam1'], default='high')
    ap.add_argument('--strengths', type=int, nargs='+', default=[0,50,100])
    ap.add_argument('--reuse-cam1-base', action='store_true',
                    help='use the verified city baseline from the original ablation run')
    args=ap.parse_args()
    if any(not 0 <= n <= 100 for n in args.strengths):
        ap.error('strengths must be percentages from 0 through 100')
    if args.reuse_cam1_base and (args.view != 'cam1' or args.scene != 'city' or args.job != 'render'):
        ap.error('--reuse-cam1-base is for render --view cam1 --scene city only')
    out=ROOT / args.scene
    out.mkdir(parents=True, exist_ok=True)
    if args.job == 'prepare':
        prepare(args.scene, out)
    elif args.job == 'features':
        features(args.scene, out)
    elif args.job == 'render':
        render(args, out)
    elif args.job == 'page':
        from original_depth_report import page
        page(out)
    else:
        from original_depth_report import compare
        compare(out, args.view, args.strengths)


@torch.no_grad()
def features(scene, out):
    from depth_pro_2 import DepthPro2
    from depth_pro_2.network.encoder import KVCache, autocast_for
    from depth_pro_2.model import to_normalized_tensor
    src = np.load(out / 'source.npy')
    assert src.shape == (N, H, W, 3)
    assert digest(out / 'source.npy') == json.loads((out / 'input.json').read_text())['rgb_sha256']
    model = DepthPro2.from_pretrained(str(DP2), strict=True, precision=torch.bfloat16).cuda().eval()
    cache = KVCache(16)
    taps = torch.empty(4, N, H//16, W//16, 384, dtype=torch.float16)
    inv = torch.empty(N, H, W)
    for i, rgb in enumerate(src):
        x = to_normalized_tensor(rgb, torch.device('cuda'))[None]
        with autocast_for(x.device, model.precision)():
            feat, grid = model.encoder.encode(x, cache)
        assert grid == (H//16, W//16) and len(feat) == 4
        taps[:, i] = torch.stack(feat).reshape(4, *grid, 384)
        inv[i] = model.decode_frame(feat, grid)[0, 0]
    assert torch.isfinite(taps).all() and torch.isfinite(inv).all() and (inv>=0).all()
    torch.save({'taps':taps,'inv':inv}, out/'features.pt')
    write_info(out/'features.json',dict(model='DepthPro2-S', layers=[3,6,9,12],
        dims=list(taps.shape), cache=16, sha256=digest(DP2/'model.safetensors'),
        features_sha256=digest(out/'features.pt'), rgb_sha256=digest(out/'source.npy')))


def high_camera(scene, feat):
    from mesh import render as project
    src, tgt, rel, _ = cameras(scene, 1.5, 10.)
    cams = dict(traj=torch.from_numpy(pack(tgt)), traj_cond=torch.from_numpy(pack(src)),
                rel_poses=torch.from_numpy(rel[:, :3].reshape(1, N, 12)).float())
    depth = FX / (W * feat['inv'])
    maps = [project(z, 1.5, 10.) for z in depth.numpy()]
    uv, z = map(np.stack, zip(*maps))
    return cams, uv, z, dict(K=[FX,FY,CX,CY], pose='comma2k19 global_pose', up_m=1.5, down_deg=10)


@torch.no_grad()
def conditioned(scene, out, view, data):
    from safetensors.torch import load_file
    from reality_view.adapter import GeometryAdapter
    meta = json.loads((out/'features.json').read_text())
    assert meta['rgb_sha256'] == digest(out/'source.npy')
    assert meta['features_sha256'] == digest(out/'features.pt')
    feat = torch.load(out/'features.pt', map_location='cpu', weights_only=True)
    if view == 'high':
        cams, uv, z, calibration = high_camera(scene, feat)
    else:
        cams, uv, z, calibration = original_camera(scene, data, feat)
    net = GeometryAdapter()
    net.load_state_dict(load_file(ADAPTER), strict=True)
    net.cuda().eval().requires_grad_(False)
    taps = feat['taps'].cuda().float().unsqueeze(1).unbind(0)
    geo = net(taps, torch.from_numpy(uv)[None].cuda(), torch.from_numpy(z)[None].cuda())
    assert geo.shape == (1, ((N-1)//4+1)*(W//16)*(H//16), 1536)
    assert torch.isfinite(geo).all() and geo.abs().max() > 0
    np.save(out / view / 'uv.npy', uv)
    np.save(out / view / 'valid.npy', np.isfinite(z))
    stats = dict(**calibration, rms=geo.square().mean().sqrt().item(), shape=list(geo.shape),
                 coverage=float(np.isfinite(z).mean()), adapter_sha256=digest(ADAPTER),
                 depth_sha256=meta['sha256'], feature_sha256=meta['features_sha256'])
    write_info(out/view/'geometry.json', stats)
    return {k:v.cuda() for k,v in cams.items()}, geo


def key(alpha):
    return 'original' if alpha == 0 else f'depth_{alpha:02}'


@torch.no_grad()
def render(args, out):
    from inference import load_pipeline, release_weight_cache, save_video
    target = out / args.view
    target.mkdir(exist_ok=True)
    info = json.loads((out/'input.json').read_text())
    cfg = config(args.scene)
    assert info['tensor_sha256'] == digest(out/'input.pt')
    assert info['rgb_sha256'] == digest(out/'source.npy')
    assert info['stage_sha256'] == digest(cfg.eval.ckpt_path)
    data = torch.load(out/'input.pt', weights_only=True, map_location='cpu')
    cams, geo = conditioned(args.scene, out, args.view, data)
    release_weight_cache(cfg)
    torch.cuda.empty_cache()
    pipe = load_pipeline(cfg)
    assert pipe.image_encoder is not None and pipe.text_encoder is not None
    source = data['cond_video']
    settings = dict(prompt=data['text'], first_frame=source[:,:,0], cond_video=source,
                    seed=0, height=H, width=W, num_frames=N, num_inference_steps=4,
                    inference_mode='any', **cams)
    for alpha in args.strengths:
        name = key(alpha)
        if alpha == 0 and args.reuse_cam1_base:
            import shutil
            base = ROOT.parent/'ablation'/'city'
            old = json.loads((base/'baseline.json').read_text())
            assert all(old[k] == info[k] for k in ('prompt','frames','fps'))
            assert old['seed']==0 and old['nfe']==4 and old['mask_calls']==0
            assert old['input_sha256']==info['source_sha256']
            assert info['stage_sha256']=='6152ef1bc25fc664674273e628e5a21dbdd9fe9f7a77264c865c3ade8e100a7c'
            assert old['sha256']==digest(base/'baseline.mp4')==digest(DATA/'city/onpolicy_epoch5_4NFE_cam1.mp4')
            shutil.copyfile(base/'baseline.mp4', target/'original.mp4')
            write_info(target/'original.json', dict(**info, alpha=0, view='cam1', seed=0,
                       mode='any', nfe=4, sha256=old['sha256'], reused=str(base/'baseline.json')))
            continue
        print('Rendering', target/name, flush=True)
        start = time.perf_counter()
        extra = {'geo_residual':geo*(alpha/100)} if alpha else {}
        result = pipe(**settings, **extra)
        sec = time.perf_counter()-start
        frames = np.stack([np.asarray(f) for f in result])
        assert frames.shape == (N,H,W,3) and frames.dtype == np.uint8
        np.save(target/(name+'.npy'), frames)
        path = target/(name+'.mp4')
        save_video(result, str(path), fps=info['fps'])
        write_info(target/(name+'.json'), dict(**info, alpha=alpha/100, view=args.view,
                   seed=0, nfe=4, mode='any', wall_sec=round(sec,2), sha256=digest(path),
                   array_sha256=digest(target/(name+'.npy')),
                   geometry_sha256=digest(target/'geometry.json')))
        torch.cuda.empty_cache()


def project_pose(depth, intrinsic, source_to_target):
    """Forward project source texel centers with near-surface Z buffering. UV are zero-based."""
    h,w = depth.shape
    y,x = np.indices((h,w), dtype='float32')
    keep = np.isfinite(depth) & (depth >= .5) & (depth <= 80)
    x,y,d = x[keep], y[keep], depth[keep]
    r,t = source_to_target[:3,:3], source_to_target[:3,3]
    p = (intrinsic @ r @ np.linalg.inv(intrinsic)).astype('float32')
    b = (intrinsic @ t).astype('float32')
    pt = p @ np.stack([x+.5, y+.5, np.ones_like(d)]) * d + b[:,None]
    keep = pt[2] > .1
    x,y = x[keep],y[keep]
    u,v,z = pt[:,keep]
    col,row = np.floor(u/z).astype(int),np.floor(v/z).astype(int)
    keep = (col>=0)&(col<w)&(row>=0)&(row<h)
    idx = row[keep]*w+col[keep]
    dist = np.full(h*w,np.inf,'float32')
    np.minimum.at(dist,idx,z[keep])
    front = dist[idx] == z[keep]
    uv = np.full((h*w,2), -1., 'float32')
    uv[idx[front]] = np.stack([x[keep][front],y[keep][front]],axis=1)
    return uv.reshape(h,w,2), dist.reshape(h,w)


def original_camera(scene, data, feat):
    """Keep the exact ViPE + cam_type=1 condition. Scale translations only for metric projection."""
    cams = {name:data[name] for name in ('traj','traj_cond','rel_poses')}
    intr = cams['traj_cond'][0,0,1:5].numpy() * [W,H,W,H]
    fx,fy,cx,cy = intr
    k = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    metric = cameras(scene,0.,0.)[0]
    vipe = cams['traj_cond'][0,:,7:].reshape(N,3,4).double().numpy()
    lengths = np.linalg.norm(vipe[:,:3,3],axis=1)
    metres = np.linalg.norm(metric[:,:3,3],axis=1)
    usable = (metres>2.) & (lengths>.1)
    if usable.sum() < N//2:
        raise ValueError('ViPE motion too small for reliable metric scale alignment')
    scale = float(np.median(metres[usable]/lengths[usable]))
    # FlashRender rel_poses maps target coordinates into the source camera.
    relative = np.tile(np.eye(4),(N,1,1))
    relative[:,:3] = cams['rel_poses'][0].reshape(N,3,4).numpy()
    relative[:,:3,3] *= scale
    depth = fx / (W*feat['inv'])
    maps = [project_pose(z,k,tr) for z,tr in zip(depth.numpy(),np.linalg.inv(relative))]
    uv,z = map(np.stack,zip(*maps))
    return cams,uv,z,dict(K=intr.tolist(),pose='ViPE + native cam_type=1',
                         metric_projection_scale=scale, projection='pixel centers + nearest z-buffer')


if __name__ == '__main__':
    main()
