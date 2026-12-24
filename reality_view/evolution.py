"""Compare saved RGB predictions on shared high-camera targets, without training."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results"
V2 = ROOT / "mid_v2/runs/holes"
V8 = ROOT / "mid_v8"


def read(path):
    return json.loads(path.read_text())


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def load(version, key, *fields):
    with np.load(ROOT / f"mid_v{version}/eval/{key}.npz") as a:
        return [a[k] for k in fields]


def early(row):
    key = row["id"]
    with np.load(V2 / "output" / f"{key}_9.npz") as a:
        rgb, gt, valid = a["source"], a["target"], a["valid"]
        predictions = {k: a[k] for k in ("raw", "v1", "ablated", "v2")}
    assert digest(rgb) == row["source_sha256"] and digest(gt) == row["target_sha256"]
    for v, prior, current in [(3, "v2", "distill"), (4, "v3", "v4"),
                              (5, "v4", "v5"), (6, "v5", "v6")]:
        mask, ref, new = load(v, key, "valid", prior, current)
        assert np.array_equal(mask, valid) and np.array_equal(ref, predictions[prior]), (key, v)
        if v == 3:
            predictions["control"] = load(3, key, "control")[0]
        predictions[f"v{v}"] = new
    return gt, ~valid, None, predictions, Counter()


def late(row):
    key = row["id"]
    with np.load(V8 / "data" / f"{key}.truth.npz") as t:
        gt, body = t["target"], t["body"]
    with np.load(V8 / "data" / f"{key}.src.npz") as src:
        hole, side = src["hole"], src["side"]
        v6, v7, v8 = load(8, key, "v6", "v7", "v8")
        assert np.array_equal(src["v6"], v6) and np.array_equal(src["v7"], v7)
        if row["split"] != "long":
            valid, base = load(6, key, "valid", "v6")
            assert np.array_equal(~valid, hole) and np.array_equal(base, v6)
            assert np.array_equal(load(7, key, "joint")[0], v7)
    # Use the V11 pose-safe replays of V9 and V10, never the old tracker caches.
    v9, v10, v11 = load(11, key, "v9", "v10", "full")
    with np.load(ROOT / "mid_v11/data" / f"{key}.npz") as a:
        active = hole & (side | (a["full"][..., 3] > 0))
    assert not np.any((v6 != v11).any(-1) & ~active)
    err = np.abs(v11.astype(np.int16) - gt).sum(-1)
    gate = Counter(pixels=hole.size, active=int(active.sum()), error=int(err.sum()),
                   locked_error=int(err[~active].sum()), locked_hole_error=int(err[hole & ~active].sum()),
                   change_vs_v10=int(np.abs(v11.astype(np.int16) - v10).sum()))
    return gt, hole, body, dict(v6=v6, v7=v7, v8=v8, v9=v9, v10=v10, v11=v11), gate


def measure(gt, hole, body, predictions):
    dt = hole[1:] | hole[:-1]
    masks = dict(hole=hole, dt=dt)
    if body is not None:
        left = np.zeros_like(body)
        for i in (1, 2, 3):
            left[i:] |= body[:-i] & ~body[i:]
        masks.update(body=body & hole, vacated=left & hole)
    counts = Counter({k: int(v.sum()) * 3 for k, v in masks.items()})
    scores = {}
    for name, pred in predictions.items():
        assert pred.shape == gt.shape and pred.dtype == gt.dtype == np.uint8
        err = pred.astype(np.int16) - gt
        if name not in ("raw", "v1"):
            assert not np.any((pred != predictions["v6"]).any(-1) & ~hole), name
        frame = np.abs(err).sum(-1)
        values = Counter({k: int(frame[m].sum()) for k, m in masks.items() if k != "dt"})
        values["dt"] = int(np.abs(np.diff(err, axis=0)[dt]).sum())
        scores[name] = values
    return counts, scores


def evaluate():
    rows = [r for r in read(ROOT / "mid_v2/pairs.json") if r["split"] == "test"]
    later = read(V8 / "schedule.json")
    check = read(ROOT / "mid_v11/metrics.json")["groups"]
    results = {}
    for split, size in [("street", 16), ("test", 48), ("confirm", 24), ("long", 16)]:
        group = rows if split == "street" else [r for r in later if r["split"] == split]
        assert len(group) == size
        frames = 0
        den, totals, gate = Counter(), defaultdict(Counter), Counter()
        records = {}
        for row in group:
            gt, hole, body, outputs, support = (early if split == "street" else late)(row)
            gate.update(support)
            frames += len(gt)
            counts, scores = measure(gt, hole, body, outputs)
            den.update(counts)
            for k, v in scores.items():
                totals[k].update(v)
            records[row["id"]] = dict(target=digest(gt), mask=digest(hole), den=counts, num=scores, gate=support)
        means = {model: {k: v[k] / den[k] for k in den} for model, v in totals.items()}
        if split != "street":
            for name, code in [("v9", "v9"), ("v10", "v10"), ("v11", "full")]:
                for k, value in means[name].items():
                    assert value == check[split]["methods"][code][k]
        print(split, frames, means, flush=True)
        results[split] = dict(frames=frames, scores=means, records=records, gate=gate)
    return results


def report(data):
    template = Path(__file__).with_suffix(".html").read_text()
    groups = {}
    for k, g in data.items():
        clips = {}
        for name, rec in g["records"].items():
            clips[name] = {m: round(err["hole"] / rec["den"]["hole"], 4) for m, err in rec["num"].items()}
        groups[k] = dict(frames=g["frames"], scores=g["scores"], clips=clips, gate=g["gate"])
    (ROOT / "evolution.html").write_text(template.replace("/*MEASURED*/", json.dumps(groups, allow_nan=False)))


if __name__ == "__main__":
    data = evaluate()
    (ROOT / "evolution.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    report(data)
