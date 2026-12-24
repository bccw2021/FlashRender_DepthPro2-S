"""Unmodified Stage 3 generator with a calibrated follow camera. No depth input yet."""
import argparse
import json
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from camera import DATA, OUT, VIEWS, N, W, H, cameras, pack
from inference import load_pipeline, load_video_with_captions, release_weight_cache, save_video


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=["city", "night", "highway"], default="city")
    p.add_argument("--views", choices=VIEWS, nargs="+", default=["mid", "roof"])
    p.add_argument("--steps", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--bench", action="store_true",
                   help="Compare 9-frame local windows and the full clip at selected NFE")
    args = p.parse_args()
    cfg = OmegaConf.load("configs/base.yaml")
    cfg.blip_path = "models/blip"
    cfg.eval.ckpt_path = "models/checkpoints/onpolicy_epoch_5.safetensors"
    cfg.eval.video_path = str(DATA / 'clips' / (args.scene + '.mp4'))
    release_weight_cache(cfg)
    data, n, fps = load_video_with_captions(cfg, DATA / args.scene)
    assert n == N and fps == 20 and cfg.eval.width == W and cfg.eval.height == H
    torch.cuda.empty_cache()
    release_weight_cache(cfg)
    pipe = load_pipeline(cfg)
    folder = OUT / args.scene
    folder.mkdir(exist_ok=True, parents=True)
    if args.bench:
        cases = [("mid", 0, 9, 4), ("mid", 0, 9, 1), ("mid", 72, 9, 4), ("mid", 0, 81, 1)]
    else:
        cases = [(v, 0, N, args.steps) for v in args.views]
    for view, offset, length, steps in cases:
        height, pitch = VIEWS[view]
        src, tgt, rel, times = cameras(args.scene, height, pitch)
        section = slice(offset, offset+length)
        ref = np.linalg.inv(src[offset])
        src, tgt = ref @ src[section], ref @ tgt[section]
        src_pack = pack(src)
        tgt_pack = pack(tgt)
        relative = rel[None, section, :3].reshape(1, length, 12)
        clip = data["cond_video"][:, :, section].contiguous()
        name = f"flash_{view}_{steps}nfe"
        if length != N:
            name += f"_t{offset}_n{length}"
        np.savez(folder / (name + ".npz"), traj=tgt_pack, traj_cond=src_pack,
                 rel_poses=relative, seconds=times[section])
        print("Retake", name, "source displacement", src[-1, :3, 3], flush=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = pipe(prompt=data["text"], first_frame=clip[:, :, 0],
                      cond_video=clip, seed=0, traj=torch.from_numpy(tgt_pack).cuda(),
                      traj_cond=torch.from_numpy(src_pack).cuda(),
                      rel_poses=torch.from_numpy(relative).float().cuda(),
                      height=H, width=W, num_frames=length, num_inference_steps=steps,
                      inference_mode="any")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(result) == length
        save_video(result, str(folder / (name + ".mp4")), fps=fps)
        metrics = dict(scene=args.scene, view=view, offset_m=height, pitch_deg=pitch,
                       prompt=data["text"], seed=0, start=offset, frames=length, nfe=steps, seconds=elapsed,
                       fps=length/elapsed, depth_conditioned=False)
        (folder / (name + ".json")).write_text(json.dumps(metrics, indent=2))
        print(metrics, flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
