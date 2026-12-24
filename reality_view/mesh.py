"""Perspective-correct reprojection maps. Missing pixels remain explicitly marked."""
from ctypes import CDLL, c_int, c_float
import json
import cv2
import numpy as np
from camera import DATA, OUT, FX, FY, CX, CY, N, H, W
from project import EXPERIMENTS

array = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
raster = CDLL(str(OUT / 'raster.so')).render
raster.argtypes = [c_int, c_int] + [c_float]*7 + [array, array, array]
raster.restype = None


def render(z, height, pitch, ratio=1.08):
    if z.shape != (H, W):
        raise ValueError(f'Unexpected depth shape: {z.shape}')
    uv = np.full((H,W,2), -1, dtype=np.float32)
    zt = np.full((H,W), np.inf, dtype=np.float32)
    raster(W, H, FX, FY, CX, CY, height, np.deg2rad(pitch), ratio, z, uv, zt)
    return uv, zt


def warp(frame, uv):
    return cv2.remap(frame, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def measure(scene):
    folder = OUT / scene
    z_stack = np.load(folder / "z_m.npy", mmap_mode="r")
    cap = cv2.VideoCapture(str(DATA / scene / 'input.mp4'))
    scores = {k: [] for k in EXPERIMENTS}
    for i, z in enumerate(z_stack):
        ok, frame = cap.read()
        assert ok
        for key, view in EXPERIMENTS.items():
            uv, zt = render(z, *view)
            mask = np.isfinite(zt)
            scores[key].append(float(mask.mean()))
            if i in (0,40,80):
                bgr = warp(frame, uv)
                if key == "identity":
                    assert np.array_equal(bgr[mask], frame[mask])
                bgr[~mask] = [43,30,31]
                cv2.imwrite(str(folder/f"mesh_{key}_{i}.png"), bgr)
                if key in ("mid", "roof"):
                    np.savez(folder/f"mesh_{key}_{i}.npz", uv=uv, z_target=zt, mask=mask)
    cap.release()
    (folder / "mesh.json").write_text(json.dumps(scores, indent=2))
    print(scene, {k:round(float(np.mean(v)), 4) for k,v in scores.items()}, flush=True)


if __name__ == '__main__':
    import sys
    # Identity on a planar scene, then a known upward shift of one meter.
    plane = np.full((H,W), 20, dtype=np.float32)
    uv, zt = render(plane, 0., 0.)
    assert np.isfinite(zt).all() and np.allclose(zt, 20.)
    uv, zt = render(plane, 1., 0.)
    assert np.allclose(uv[240,416], [416,240-FY/20], atol=.001)
    for name in sys.argv[1:] or ['city', 'highway', 'night']:
        measure(name)
