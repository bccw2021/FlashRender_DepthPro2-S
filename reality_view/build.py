"""Assemble the Chinese plan and embed the measured samples in one HTML file."""
import base64
import json
from pathlib import Path
import cv2
import numpy as np

from camera import ROOT, OUT, VIEWS

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def frame(path):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    ok, buf = cv2.imencode(".webp",img,[cv2.IMWRITE_WEBP_QUALITY,83])
    assert ok
    return "data:image/webp;base64," + base64.b64encode(buf).decode("ascii")


def main():
    data = {}
    for scene in ("city", "highway", "night"):
        folder = OUT / scene
        m = read(folder/"mesh.json")
        depth = read(folder/"depth.json")
        series = dict(mesh={k:100*float(np.mean(v)) for k,v in m.items()},
                      point={k:100*v["coverage"] for k,v in read(folder/"coverage.json").items()},
                      stats=depth, images={})
        for i in [0,40,80]:
            for name in ["source","depth"]:
                series["images"][f"{name}_{i}"] = frame(folder / f"{name}_{i}.jpg")
            for key in VIEWS:
                for name in [key,"mesh_"+key]:
                    series["images"][f"{name}_{i}"] = frame(folder / f"{name}_{i}.png")
            if scene == "city":
                for k in ["mid_4nfe", "roof_4nfe","mid_1nfe"]:
                    series["images"][f"{k}_{i}"] = frame(folder / f"flash_{k}_{i}.jpg")
        data[scene] = series
    bench = []
    for key in ["mid_4nfe", "roof_4nfe","mid_1nfe","mid_4nfe_t0_n9","mid_1nfe_t0_n9","mid_4nfe_t72_n9"]:
        d = OUT/"city"
        meta = read(d/f"flash_{key}.json")
        proxy = read(d/f"compare_{key}.json")
        bench.append(dict(key=key, meta=meta, gap=proxy["mean_mae"],
                          first=proxy["first9"], last=proxy["last9"]))
    tail = frame(OUT / "city" / "flash_mid_4nfe_t72_n9_80.jpg")
    obj = dict(data=data, bench=bench, views=VIEWS, tail=tail)
    template=(HERE / "plan.html").read_text()
    doc = template.replace("@@DATA@@",json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    dest = ROOT / "RealityView-Plan.html"
    dest.write_text(doc)
    print(dest,dest.stat().st_size)


if __name__ == "__main__":
    main()
