"""Make a labeled 2x2 diagnostic video and measure agreement with a proxy, never ground truth."""
import cv2
import json
import numpy as np
from pathlib import Path
import subprocess
from camera import DATA, OUT, N, H, W
from mesh import render, warp
from project import depth_vis


def label(frame, name):
    frame = cv2.resize(frame, (624, 360), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (0,0), (623,28), (33,35,34), -1)
    cv2.putText(frame, name, (9,20), cv2.FONT_HERSHEY_SIMPLEX, .51, (235,245,240), 1, cv2.LINE_AA)
    return frame


def compare(scene, spec):
    folder = OUT / scene
    info = json.loads(spec.read_text())
    n, start = info["frames"], info.get("start",0)
    z = np.load(folder / "z_m.npy", mmap_mode="r")
    original = cv2.VideoCapture(str(DATA/scene/"input.mp4"))
    original.set(cv2.CAP_PROP_POS_FRAMES, start)
    synth = cv2.VideoCapture(str(spec.with_suffix(".mp4")))
    assert synth.isOpened() and synth.get(cv2.CAP_PROP_FPS)==20
    view = info['view']
    height, pitch = info['offset_m'], info['pitch_deg']
    name = spec.stem.replace("flash_", "compare_")
    encoder = subprocess.Popen([
        "ffmpeg","-v","error","-nostdin","-y","-f","rawvideo","-s","1248x720","-pix_fmt","bgr24",
        "-r","20","-i","pipe:0","-c:v","libx264","-crf","16","-threads","3","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(folder/(name+'.mp4'))], stdin=subprocess.PIPE)
    gap = []
    for j in range(n):
        i = start+j
        ok, src = original.read()
        ok2, gen = synth.read()
        assert ok and ok2 and src.shape == gen.shape == (H,W,3)
        uv, zt = render(z[i], height, pitch)
        support = np.isfinite(zt)
        mesh = warp(src, uv)
        mesh[~support] = [43,30,31]
        gap.append(float(cv2.absdiff(gen,mesh)[support].mean()))
        if j in (0,n//2,n-1):
            cv2.imwrite(str(folder/(spec.stem+f'_{i}.jpg')),gen)
        panel = np.vstack([
            np.hstack([label(src, f"01  Source / {scene} / {i/20:.2f} s"),
                       label(depth_vis(z[i]),"02  DepthPro2-S / estimated Z, 0.5-80 m")]),
            np.hstack([label(mesh,f"03  Reprojection / +{height:.1f} m / down {pitch:.0f} deg / support {support.mean():.0%}"),
                       label(gen, f"04  FlashRender / {info['nfe']} NFE / GENERATED / no UVE input")])])
        encoder.stdin.write(panel.tobytes())
    encoder.stdin.close()
    assert encoder.wait() == 0
    assert not synth.read()[0]
    original.release()
    synth.release()
    stats = dict(reference="DepthPro2-S mesh on valid pixels only; not ground truth",
                 frames=n, start=start, view=view, nfe=info["nfe"], rgb_mae=gap,
                 mean_mae=float(np.mean(gap)), first9=float(np.mean(gap[:9])), last9=float(np.mean(gap[-9:])))
    (folder / (name + ".json")).write_text(json.dumps(stats,indent=2))
    print(name, stats['mean_mae'], stats['first9'], stats['last9'], flush=True)


if __name__ == "__main__":
    import sys
    for scene in sys.argv[1:] or ["city"]:
        for spec in sorted((OUT/scene).glob("flash_*.json")):
            name = spec.stem.replace("flash_", "compare_")
            done = spec.with_name(name+".json")
            if done.exists() and done.with_suffix(".mp4").exists() and done.stat().st_mtime > max(
                    p.stat().st_mtime for p in (spec, spec.with_suffix('.mp4'), spec.parent/'z_m.npy',
                                                 Path(__file__), Path(__file__).with_name('mesh.py'), OUT/'raster.so')):
                continue
            compare(scene, spec)
