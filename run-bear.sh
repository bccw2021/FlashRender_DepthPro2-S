#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export TORCH_HOME="$PWD/models/torch"
export HF_HOME="$PWD/models/hf"
export IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
export OMP_NUM_THREADS=4
export FLASHRENDER_RELEASE_CACHE=1
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
python inference.py blip_path=models/blip \
  eval.ckpt_path=models/checkpoints/onpolicy_epoch_5.safetensors \
  eval.num_inference_steps=4 eval.inference_mode=any \
  eval.cam_type=1 eval.video_path=example_data/bear
python - <<'PY'
from pathlib import Path
import cv2
import numpy as np

root = Path("results/bear")
for key in ("intrinsics", "pose"):
    data = np.load(root / "input" / key / "input.npz")["data"]
    if len(data) != 81 or not np.isfinite(data).all():
        raise ValueError(f"Invalid {key} data")
for name in ("input.mp4", "onpolicy_epoch5_4NFE_cam1.mp4"):
    video = cv2.VideoCapture(str(root / name))
    fps = video.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame.shape != (480, 832, 3) or frame.std() < 1:
            raise ValueError(f"Invalid {name} frame {count}")
        count += 1
    video.release()
    if count != 81 or abs(fps - 30) > 0.01:
        raise ValueError(f"Unexpected video metadata for {name}: {count} frames, {fps} fps")
    print(f"{root / name}: {count} frames, 832x480, {fps} fps")
PY
ffmpeg -loglevel error -y -i results/bear/input.mp4 -i results/bear/onpolicy_epoch5_4NFE_cam1.mp4 \
  -filter_complex "hstack=inputs=2" -threads 4 -c:v libx264 -crf 16 -preset fast \
  -pix_fmt yuv420p -movflags +faststart results/bear/comparison.mp4
python evaluate.py --pose-only --data_path results/bear/onpolicy_epoch5_4NFE_cam1.mp4
