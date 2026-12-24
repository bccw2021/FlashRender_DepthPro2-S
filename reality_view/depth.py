"""Causal DepthPro2-S with a shared encoder, no downloads and no focal head."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from depth_pro_2 import DepthPro2
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.encoder import KVCache, autocast_for
from camera import DATA, OUT, W, H, FX, FY, CX, CY, N, cameras


@torch.inference_mode()
def run(scene, model, device, window):
    folder = OUT / scene
    folder.mkdir(exist_ok=True, parents=True)
    src, _, _, times = cameras(scene, 0, 0)
    cap = cv2.VideoCapture(str(DATA / scene / "input.mp4"))
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS) == 20
    cache = KVCache(window)
    check = model.stream(mode="unbuffered", f_px=FX, window=window)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
    depths, latency = [], []
    for i in range(N):
        ok, bgr = cap.read()
        assert ok and bgr.shape == (H, W, 3)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sync()
        t0 = perf_counter()
        x = to_normalized_tensor(rgb, device)
        # Both dimensions are multiples of 32, as required by predict_inverse_depth.
        with autocast_for(device, model.precision)():
            taps, grid = model.encoder.encode(x[None], cache)
        inv = model.decode_frame(taps, grid)[0, 0]
        depth = FX / (W * inv)
        sync()
        latency.append((perf_counter() - t0) * 1e3)
        if i < 3:
            ref = check.step(x)[0]["depth"]
            torch.testing.assert_close(depth, ref, rtol=1e-5, atol=1e-5)
        if i == 2:
            del check
        assert grid == (30, 52) and len(taps) == 4 and all(t.shape == (1, 1560, 384) for t in taps)
        if i in [0, 40, 80]:
            torch.save({f"block_{b}": t[0].reshape(30, 52, 384).cpu()
                        for b, t in zip(model.encoder.reassembled_blocks, taps)}, folder / f"features_{i:03}.pt")
        depths.append(depth.cpu().numpy())
    assert not cap.read()[0]
    cap.release()
    depths = np.stack(depths)
    assert not np.isnan(depths).any() and (depths > 0).all()
    np.save(folder / "z_m.npy", depths)
    np.savez(folder / "camera.npz", src_c2w=src, intrinsics=[FX,FY,CX,CY], time=times)
    steady = latency[window:]
    pose = np.load(DATA / scene / "input/pose/input.npz")['data']
    stats = dict(scene=scene, frames=N, model="DepthPro2-S", params=sum(p.numel() for p in model.parameters()),
                 device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                 precision=str(model.precision), window=window, intrinsics=[FX, FY, CX, CY],
                 vipe_fx=float(np.load(DATA/scene/"input/intrinsics/input.npz")["data"][0,0]),
                 vipe_displacement=float(np.linalg.norm(pose[-1,:3,3]-pose[0,:3,3])),
                 pose_displacement_m=float(np.linalg.norm(src[-1,:3,3])),
                 tap_shape=list(taps[0].shape), grid=list(grid), tap_dtype=str(taps[0].dtype),
                 frame_ms=latency, p50_ms=float(np.median(steady)), p95_ms=float(np.percentile(steady,95)),
                 throughput=1000/float(np.mean(steady)))
    (folder / "depth.json").write_text(json.dumps(stats, indent=2))
    print({k:v for k,v in stats.items() if k != "frame_ms"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path.home() / "depth-pro-2/DepthPro2-S")
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--scenes", nargs="+", choices=["city","night","highway"], default=["city","highway","night"])
    args = p.parse_args()
    assert 0 < args.window < N and (args.weights / "model.safetensors").is_file()
    device = torch.device(args.device)
    model = DepthPro2.from_pretrained(str(args.weights), strict=True,
                precision=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval()
    for scene in args.scenes:
        run(scene, model, device, args.window)
