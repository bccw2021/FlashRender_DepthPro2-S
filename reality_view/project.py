"""Measure point coverage. A hit is not a guarantee of correct depth, motion or visibility."""
import argparse
import csv
import json

import cv2
import numpy as np

from camera import DATA, OUT, N, H, W, FX, FY, CX, CY, VIEWS, offset

X = (np.arange(W, dtype='float32') + .5 - CX) / FX
Y = (np.arange(H, dtype='float32')[:, None] + .5 - CY) / FY
EXPERIMENTS = {**VIEWS, "fixed0": (0., 10.), "fixed3": (3., 10.), "fixed5": (5., 10.)}
D_MIN, D_MAX = .5, 80.


def project(z, height, pitch, bgr=None):
    """Single-frame pinhole forward warp, nearest pixel, frontmost point per pixel."""
    keep = np.isfinite(z) & (z >= D_MIN) & (z <= D_MAX)
    depth = np.where(keep, z, 1.)
    r = offset(height, pitch)[:3, :3].astype('float32')
    y = Y * depth + height
    ty = r[1, 1] * y + r[2, 1] * depth
    tz = r[1, 2] * y + r[2, 2] * depth
    keep &= tz > .1
    denom = np.where(keep, tz, 1.)
    u = np.floor(FX * X * depth / denom + CX).astype('int32')
    v = np.floor(FY * ty / denom + CY).astype('int32')
    keep &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ids = (v*W + u)[keep]
    zv = tz[keep]
    front = np.full(W*H, np.inf, dtype='float32')
    np.minimum.at(front, ids, zv)
    valid = np.isfinite(front).reshape(H, W)
    if bgr is None:
        return valid, None
    visible = zv == front[ids]
    warp = np.full((H*W, 3), (43, 30, 31), dtype=np.uint8)
    warp[ids[visible]] = bgr[keep][visible]
    return valid, warp.reshape(H, W, 3)


def depth_vis(z):
    a = np.log(np.clip(z, 1, D_MAX)) / np.log(D_MAX)
    image = cv2.applyColorMap(np.uint8((1-a)*255), cv2.COLORMAP_TURBO)
    image[~np.isfinite(z) | (z > D_MAX) | (z < D_MIN)] = [43, 30, 31]
    return image


def run(scene):
    folder = OUT / scene
    z_stack = np.load(folder / "z_m.npy", mmap_mode="r")
    cap = cv2.VideoCapture(str(DATA / scene / 'input.mp4'))
    assert z_stack.shape == (N, H, W)
    rows = []
    for i, z in enumerate(z_stack):
        ok, bgr = cap.read()
        assert ok
        sample = i in [0, 40, 80]
        if sample:
            cv2.imwrite(str(folder / f"source_{i}.jpg"), bgr)
            cv2.imwrite(str(folder / f"depth_{i}.jpg"), depth_vis(z))
        for name, (height, pitch) in EXPERIMENTS.items():
            mask, pred = project(z, height, pitch, bgr if sample else None)
            if name == "identity":
                assert np.array_equal(mask, (z>=D_MIN) & (z<=D_MAX))
                if sample:
                    assert np.array_equal(pred[mask], bgr[mask])
            if sample:
                cv2.imwrite(str(folder / f"{name}_{i}.png"), pred)
            rows.append(dict(scene=scene, frame=i, view=name, height=height, pitch=pitch,
                             coverage=float(mask.mean()), bottom_half=float(mask[H//2:].mean())))
    cap.release()
    with (folder / "coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {name: {k: float(np.mean([r[k] for r in rows if r["view"] == name]))
                      for k in ["coverage", "bottom_half"]} for name in EXPERIMENTS}
    (folder / "coverage.json").write_text(json.dumps(summary, indent=2))
    print(scene, {k:round(v["coverage"], 3) for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", nargs="+", default=["city", "highway", "night"])
    for scene in p.parse_args().scenes:
        run(scene)
