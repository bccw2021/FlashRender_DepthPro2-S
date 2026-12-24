"""Offline experiments on the 81 frames used by run-comma2k19.sh."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/comma2k19"
OUT = ROOT / "results/reality"
W, H, N = 832, 480, 81
# 1164x874 EON nominal calibration, resized to 832x625 then cropped 72 px from top.
FX, FY, CX, CY = 910 * W / 1164, 910 * 625 / 874, 416.0, 240.5
VIEWS = {"identity": (0., 0.), "low": (0.5, 5.), "mid": (1.5, 10.),
         "high": (3., 15.), "roof": (5., 20.)}


def offset(height, pitch):
    # OpenCV c2w. Positive pitch below the horizon is a negative local X rotation.
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("x", -pitch, degrees=True).as_matrix()
    t[1, 3] = -height
    return t


def cameras(scene, height, pitch):
    folder = Path((DATA / scene / "source.txt").read_text().strip()).parent / "global_pose"
    times, pos, quat = [np.load(folder / f, allow_pickle=False)[:N].astype(np.float64)
                        for f in ("frame_times", "frame_positions", "frame_orientations")]
    assert len(times) == N and np.max(np.abs(times - times[0] - np.arange(N) / 20)) < 0.025
    # comma2k19/utils/camera.py: device x forward, y right, z down.
    ecef_from_device = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    ecef_from_view = ecef_from_device[:, :, [1, 2, 0]]
    src = np.tile(np.eye(4), (N, 1, 1))
    src[:, :3, :3] = ecef_from_view[0].T @ ecef_from_view
    src[:, :3, 3] = (pos - pos[0]) @ ecef_from_view[0]
    assert src[-1, 2, 3] > .95 * np.linalg.norm(src[-1, :3, 3])
    target = src @ offset(height, pitch)
    relative = np.linalg.inv(src) @ target
    assert np.allclose(relative, offset(height, pitch), atol=1e-7)
    return src, target, relative, times - times[0]


def pack(c2w):
    intrinsics = np.tile([0., FX/W, FY/H, CX/W, CY/H, 0., 0.], (len(c2w), 1))
    return np.concatenate([intrinsics, c2w[:, :3].reshape(len(c2w), 12)], axis=1)[None].astype('float32')

