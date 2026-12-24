"""One-condition-at-a-time inference on a previously prepared comma2k19 clip."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from omegaconf import OmegaConf
from inference import load_pipeline, load_video_with_captions, release_weight_cache, save_video

CASES = (
    "baseline", "seed1", "empty_caption", "no_text", "no_clip", "no_video",
    "static_source", "static_target", "no_relative", "no_rays", "no_phase",
    "no_geometry", "zero_noise", "focal80",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def camera_inputs(data, case):
    src = data["traj_cond"].clone()
    tgt = data["traj"].clone()
    rel = data["rel_poses"]
    if case == "focal80":
        src[..., 1:3] *= .8
        tgt[..., 1:3] *= .8
    if case in ("static_source", "static_target"):
        changed = src if case == "static_source" else tgt
        changed[..., 7:] = torch.eye(4, dtype=changed.dtype)[:3].reshape(12)
        def matrix(camera):
            shape = camera.shape[:2]
            out = torch.eye(4, dtype=torch.float64).repeat(*shape, 1, 1)
            out[..., :3, :] = camera[..., 7:].reshape(*shape, 3, 4)
            return out
        relative = torch.linalg.inv(matrix(src)) @ matrix(tgt)
        rel = relative[..., :3, :].flatten(-2).to(rel.dtype)
    return dict(traj=tgt.cuda(), traj_cond=src.cuda(), rel_poses=rel.cuda())


def masked_modules(dit, case):
    if case == "no_text":
        yield dit.text_embedding
    if case == "no_clip":
        yield dit.img_emb
    if case in ("no_relative", "no_geometry"):
        yield dit.rel_pose_embedding
    if case in ("no_rays", "no_geometry"):
        yield dit.control_adapter
    if case == "no_phase":
        for block in dit.blocks:
            yield block.self_attn.rope_phase_qk
            yield block.self_attn.rope_phase_vo


@torch.no_grad()
def generate(pipe, data, cfg, case, frames, fps, out):
    hits = 0
    steps = 0
    original_fn = pipe.model_fn
    def mask(module, args, output):
        nonlocal hits
        hits += 1
        return torch.zeros_like(output)

    def predict(**kw):
        nonlocal steps
        if case == "no_video":
            kw["y"] = torch.zeros_like(kw["y"])
        if case == "zero_noise" and steps == 0:
            # The scheduler reads this same initial latent after the first forward.
            kw["latents"].zero_()
        steps += 1
        return original_fn(**kw)

    targets = list(masked_modules(pipe.dit, case))
    hooks = [mod.register_forward_hook(mask) for mod in targets]
    pipe.model_fn = predict
    started = perf_counter()
    prompt = "" if case == "empty_caption" else data["text"]
    seed = int(case == "seed1")
    try:
        video = pipe(
            prompt=prompt, first_frame=data["cond_video"][:, :, 0],
            cond_video=data["cond_video"], seed=seed, **camera_inputs(data, case),
            height=cfg.eval.height, width=cfg.eval.width, num_frames=frames,
            num_inference_steps=4, inference_mode="any",
        )
    finally:
        pipe.model_fn = original_fn
        for hook in hooks:
            hook.remove()
    assert steps == 4 and hits == len(targets)*steps, (case, steps, hits)
    assert len(video) == frames
    elapsed = perf_counter() - started
    tmp = out / (case + ".partial.mp4")
    save_video(video, str(tmp), fps=fps)
    dest = out / (case + ".mp4")
    tmp.replace(dest)
    info = dict(case=case, prompt=prompt, seed=seed, fps=fps, frames=frames,
                mask_calls=hits, nfe=steps, seconds=round(elapsed, 2),
                sha256=digest(dest), input_sha256=digest(Path(cfg.eval.video_path)))
    (out / (case + ".json")).write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["city", "highway", "night"], default="city")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    out = Path("results/ablation") / args.scene
    out.mkdir(exist_ok=True, parents=True)
    base = Path("results/comma2k19")
    cfg = OmegaConf.load("configs/base.yaml")
    cfg.blip_path = "models/blip"
    cfg.eval.video_path = str(base / "clips" / (args.scene + ".mp4"))
    cfg.eval.ckpt_path = "models/checkpoints/onpolicy_epoch_5.safetensors"
    cfg.eval.cam_type = cfg.eval.cam_speed = 1
    release_weight_cache(cfg)
    data, frames, fps = load_video_with_captions(cfg, base / args.scene)
    assert frames == 81 and fps == 20 and data["text"]
    print("Caption:", data["text"], flush=True)
    torch.cuda.empty_cache()
    release_weight_cache(cfg)
    pipe = load_pipeline(cfg)
    for case in args.cases:
        print("Running", case, flush=True)
        generate(pipe, data, cfg, case, frames, fps, out)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
