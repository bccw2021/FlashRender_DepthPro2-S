"""Re-run both selected checkpoints, then compare online evaluation to saved buffers."""
import json
import numpy as np
import torch
from safetensors import safe_open

from v3_train import samples
from v5_engine import ROOT, models, candidates, inputs
from v5_evaluate import cases, data, replay
from v5_motion import validate, road
from v5_regions import regions
from v5_train import objective


def selected_score(stage):
    with safe_open(ROOT/'weights'/(stage+'.safetensors'),framework='np') as f:
        return float(f.metadata()['score'])


def compare_adaptation(nets, records):
    """Hold the entire V5 postprocessing constant while swapping motion weights."""
    variants = dict(adapted=nets, frozen=(models(adapt=False)[0], *nets[1:]))
    deployed = {r['name']:r for r in json.loads((ROOT/'road.json').read_text())['rows']}
    rows = []
    for r in records:
        name = r['id']
        if name not in deployed:
            continue
        clip = torch.load(ROOT/'real'/(name+'.pt'),weights_only=True,mmap=True)
        obs = inputs(clip, slice(0,5))
        row = dict(id=name, split=r['split'])
        for key, weights in variants.items():
            info = candidates(weights,obs,r['K'])[2]
            fg = info['vehicle'][4,1::2,1::2].cpu().numpy() >= .5
            row[key] = {metric:float(fg[mask].mean()) if mask.any() else None
                        for metric,mask in zip(('hit','road','lower'),regions(name))}
        assert row['adapted'] == deployed[name]['v5']
        rows.append(row)
    assert len(rows) == 24
    stats = {}
    for split in ('test','confirm'):
        batch = [r for r in rows if r['split']==split]
        stats[split] = {key:{k:float(np.mean([r[key][k] for r in batch if r[key][k] is not None]))
                             for k in ('hit','road','lower')} for key in variants}
    return dict(stats=stats, rows=rows)


@torch.no_grad()
def main():
    val, _, _ = samples()
    records = json.loads((ROOT/'real.json').read_text())
    nets = models()
    score = validate(nets[0],val,[road(r) for r in records if r['split']=='val'])['score']
    nets[0].eval()
    temporal = torch.stack([objective(nets,r)[1] for r in val]).mean(0)[0].item()
    result = dict(motion=score, temporal=temporal)
    print('verification',result)
    for key,value in result.items():
        assert np.isclose(value,selected_score(key),atol=1e-5,rtol=1e-5), key
    result['adaptation'] = compare_adaptation(nets, records)
    print(result['adaptation']['stats'])
    count = frames = 0
    for r in cases():
        name = r['id']
        pred = replay(nets, inputs(data(r)), r['K'])
        with np.load(ROOT/'eval'/(name+'.npz')) as old:
            for key, array in pred.items():
                assert np.array_equal(array, old[key]), (name,key)
        count += 1
        frames += r['frames']
        if count % 10 == 0:
            print('replayed',count)
    assert count == 79 and frames == 1407
    result.update(clips=count, frames=frames)
    (ROOT/'recheck.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('complete',count,frames)


if __name__=='__main__':
    main()
