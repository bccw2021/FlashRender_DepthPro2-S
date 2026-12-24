"""Compare decoded frames against the full model, and score rotations via ViPE."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity
import torch

from ablate import CASES, digest
from flashrender_utils.eval_utils import eval_rot
from flashrender_utils.model_utils import make_camera_trajectory


def decoded(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 20) > 0.01:
            raise ValueError(f"Cannot read {path} at 20 fps")
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(frame)
        if len(frames) != 81 or any(f.shape != (480, 832, 3) for f in frames):
            raise ValueError(f"Wrong frame count or shape for {path}")
        return frames
    finally:
        video.release()


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def video_metrics(path, baseline, source_gray):
    frames = decoded(path)
    grays = [gray(frame) for frame in frames]
    gray_std = [float(frame.std()) for frame in grays]
    ssim = [structural_similarity(a, gray(b), data_range=255)
            for a, b in zip(grays, baseline)]
    vs_source = [structural_similarity(a, b, data_range=255)
                 for a, b in zip(grays, source_gray)]
    mae = [cv2.absdiff(a, b).mean() for a, b in zip(frames, baseline)]
    movement = [cv2.absdiff(a, b).mean() for a, b in zip(frames, frames[1:])]
    summary = dict(ssim=round(float(np.mean(ssim)), 5), mae=round(float(np.mean(mae)), 3),
                   first_ssim=round(float(vs_source[0]), 5),
                   source_ssim=round(float(np.mean(vs_source)), 5),
                   flat_frames=sum(std < 5 for std in gray_std),
                   temporal_mae=round(float(np.mean(movement)), 3))
    return summary, ssim, vs_source, mae, gray_std


def frame_scores(path, cache_key, baseline, source_gray):
    """Reuse CPU measurements when adding ViPE scores to a visual-only run."""
    directory = path.parent / 'frame_scores'
    directory.mkdir(exist_ok=True)
    cache = directory / (path.stem + '.json')
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved['key'] == cache_key:
            return saved['values']
    values = video_metrics(path, baseline, source_gray)
    tmp = cache.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(key=cache_key, values=values), allow_nan=False))
    tmp.replace(cache)
    return values


def estimate(path, sha, source):
    ref = source / 'onpolicy_epoch5_4NFE_cam1.mp4'
    # Identical decoded content can reuse the previous ViPE estimate.
    cached = ref.with_suffix('') / 'pose' / (ref.stem + '.npz')
    if ref.is_file() and cached.is_file() and digest(ref) == sha:
        return cached
    directory = path.parent / 'poses' / (path.stem + '-' + sha[:12])
    directory.mkdir(exist_ok=True, parents=True)
    pose = directory / 'pose' / (path.stem + '.npz')
    if not pose.exists():
        with (directory / 'vipe.log').open('w') as log:
            subprocess.run(['vipe', 'infer', path, '--output', directory,
                            '--pipeline', 'only_pose'], stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    return pose


def get_heading(poses):
    rotation = poses[0, :3, :3].T @ poses[:, :3, :3]
    return np.degrees(np.arctan2(rotation[:, 0, 2], rotation[:, 2, 2]))


def camera_metrics(path, reference, case):
    raw = np.load(path)['data']
    if raw.shape != (81, 4, 4) or not np.isfinite(raw).all():
        raise ValueError(f'Invalid pose in {path}')
    pred = torch.as_tensor(raw[:, :3, :3], dtype=torch.float32)
    target = torch.as_tensor(reference[:, :3, :3], dtype=torch.float32)
    own = torch.eye(3).repeat(81, 1, 1) if case == 'static_target' else target
    yaw = get_heading(raw)
    error = round(eval_rot(own, pred), 3)
    return dict(yaw_deg=round(float(yaw[-1]), 3), rot_error=error,
                rot_vs_right=round(eval_rot(target, pred), 3) if case == 'static_target' else error), yaw


def save_rows(path, rows):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="city", choices=["city", "night", "highway"])
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait per pending video")
    parser.add_argument("--visual-only", action="store_true", help="CPU frame statistics only")
    args = parser.parse_args()
    out = Path('results/ablation') / args.scene
    source = Path('results/comma2k19') / args.scene
    cfg = OmegaConf.load('configs/base.yaml')
    cfg.eval.cam_type = cfg.eval.cam_speed = 1
    target = make_camera_trajectory(cfg, 81)
    clip_hash = digest(source.parent / 'clips' / (args.scene + '.mp4'))
    source_gray = [gray(frame) for frame in decoded(source / 'input.mp4')]
    cases = list(dict.fromkeys(['baseline'] + args.cases))
    name = 'frames' if args.visual_only else 'metrics'
    suffix = '_subset' if set(cases) != set(CASES) else ''
    rows = []
    curves = []
    for case in cases:
        path = out / (case + '.mp4')
        deadline = time.monotonic() + args.wait
        while not path.with_suffix('.json').exists() and time.monotonic() < deadline:
            time.sleep(4)
        info = json.loads(path.with_suffix('.json').read_text())
        assert digest(path) == info['sha256'] and info['input_sha256'] == clip_hash
        if case == 'baseline':
            baseline = decoded(path)
            inputs = [digest(Path(__file__)), digest(source / 'input.mp4'), info['sha256']]
        summary, ssim, vs_source, mae, gray_std = frame_scores(
            path, inputs + [info['sha256']], baseline, source_gray)
        row = dict(case=case, **summary)
        print('Visual', row, flush=True)
        if not args.visual_only:
            try:
                # A mostly featureless clip cannot support a meaningful camera fit.
                if summary['flat_frames'] > len(gray_std) // 2:
                    raise ValueError('Most frames have grayscale standard deviation below 5')
                pose = estimate(path, info['sha256'], source)
                pose_summary, yaw = camera_metrics(pose, target, case)
                row.update(pose_summary)
            except (subprocess.SubprocessError, OSError, ValueError) as e:
                print('Pose unavailable:', case, e, flush=True)
                row.update(yaw_deg=None, rot_error=None, rot_vs_right=None)
                yaw = [None] * 81
            desired = np.zeros(81) if case == 'static_target' else get_heading(target)
            for i in range(81):
                curves.append(dict(case=case, frame=i, time_sec=i/20,
                                   ssim=round(float(ssim[i]), 6), source_ssim=round(float(vs_source[i]), 6),
                                   mae=round(float(mae[i]), 4), gray_std=round(gray_std[i], 4),
                                   yaw_deg=None if yaw[i] is None else round(float(yaw[i]), 4),
                                   target_deg=round(float(desired[i]), 4)))
            save_rows(out / f'curves{suffix}.csv', curves)
        print('Complete', row, flush=True)
        rows.append(row)
        save_rows(out / f'{name}{suffix}.csv', rows)


if __name__ == '__main__':
    main()
