"""Offline consistency checks for training, data splits, causal evaluation and exports."""
from collections import Counter
import hashlib
import json
import cv2
import torch
import numpy as np
from safetensors import safe_open
from v3_check import verify_video
from v3_train import samples
from v5_metrics import ROOT, METHODS, cases, groups
from v5_regions import regions


def read_json(name):
    return json.loads((ROOT / (name + '.json')).read_text())


def main():
    val, train, _ = samples()
    test = list(cases())
    extra = read_json('extra')
    real = read_json('real')
    road = read_json('road')
    media = read_json('media')
    metrics = read_json('metrics')
    assert groups(metrics['rows']) == metrics['groups']
    assert len(test) == len(media) == 79
    assert set(media) == set(metrics['rows']) == {r['id'] for r in test}
    assert len({r['seed'] for r in extra}) == len(extra) == 40
    assert not {r['seed'] for r in extra} & {r['seed'] for r in train+val}
    assert not {r['source_sha256'] for r in test} & {r['source_sha256'] for r in train+val}
    assert len({r['group'] for r in real}) == len({r['source_sha256'] for r in real}) == len(real) == 60
    assert Counter(r['split'] for r in real) == dict(train=32, val=4, test=12, confirm=12)
    assert not {r['group'] for r in test} & {r['group'] for r in real if r['split'] in ('test','confirm')}
    result = dict(steps={}, valid=0, frames=0, stream={}, prefix={}, videos=0, sprites=0, marked={})
    for r in real + extra:
        folder = 'extra' if r['id'].startswith('hold_') else 'real'
        d = torch.load(ROOT / folder / (r['id'] + '.pt'), mmap=True, weights_only=True)
        assert d['meta'] == r
        assert hashlib.sha256(d['src'].numpy().tobytes()).hexdigest() == r['source_sha256']
    for split in ('test','confirm'):
        batch = [r for r in road['rows'] if r['split'] == split]
        assert len(batch) == 12
        result['marked'][split] = sum(bool(regions(r['name'])[0].any()) for r in batch)
        for r in batch:
            assert cv2.imread(str(ROOT / 'media' / (r['name']+'.png'))).shape == (256,1248,3)
        for key in ('v4','v5'):
            for metric, expected in road['stats'][split][key].items():
                vals = [r[key][metric] for r in batch if r[key][metric] is not None]
                assert len(vals) == (result['marked'][split] if metric=='hit' else 12)
                assert np.isclose(np.mean(vals), expected)
    train_names = {r['id'] for r in train}
    for stage, n in [('motion',640), ('temporal',1256)]:
        rows = [json.loads(s) for s in (ROOT/'weights'/(stage+'.jsonl')).read_text().splitlines()]
        assert len(rows) == len({r['id'] for r in rows}) == n
        assert all(np.isfinite(r['loss']) and r['id'] in train_names and r['step']==i
                   for i,r in enumerate(rows,1))
        if stage == 'motion':
            assert Counter(r['road'] for r in rows) == {r['id']:20 for r in real if r['split']=='train'}
        best = min((r for r in rows if 'validation' in r), key=lambda r:r['validation']['score'])
        with safe_open(ROOT/'weights'/(stage+'.safetensors'), framework='np') as f:
            assert int(f.metadata()['step']) == best['step']
            assert all(np.isfinite(f.get_tensor(k)).all() for k in f.keys())
            params = sum(f.get_tensor(k).size for k in f.keys())
        result['steps'][stage] = dict(n=n, best=best['step'], parameters=params)
    print(result)
    for r in test:
        name, n = r['id'], r['frames']
        assert name not in train_names and media[name]['frames'] == n
        with np.load(ROOT/'eval'/(name+'.npz')) as a:
            mask, age = a['valid'], a['age']
            assert len(mask)==n and not age[mask].any()
            assert (age <= np.arange(n)[:,None,None]).all()
            anchor = a['v4'][mask]
            for method in METHODS[1:]:
                assert np.array_equal(a[method][mask], anchor), (name,method)
            tracks = read_json('media/'+name+'.tracks')['frames']
            assert len(tracks) == n
            for frame,record in zip(a['tracks'],tracks):
                assert frame[frame[:,0]>0].tolist() == record
            result['valid'] += int(mask.sum())
            result['frames'] += n
            if 'prefix' in a:
                result['prefix'][name] = int(a['prefix'])
            if name in ('city','city832'):
                stream = np.load(ROOT/(name+'_stream.npy'))
                diff = np.abs(stream.astype('int16')-a['v5'])
                result['stream'][name] = dict(mae=float(diff.mean()), maximum=int(diff.max()))
                print(name,result['stream'][name])
                assert not diff.any()
        c, rows, w, h = media[name]['layout']
        for k in media[name]['channels']:
            assert cv2.imread(str(ROOT/'media'/f'{name}.{k}.webp')).shape == (rows*h,c*w,3)
            result['sprites'] += 1
        for k in (['v5','compare','tracks'] if n>9 else ['v5','compare']):
            verify_video(ROOT/'media'/f'{name}.{k}.mp4',n)
            result['videos'] += 1
    assert len(result['prefix']) == 6
    verify_video(ROOT/'demo.mp4',81)
    result['videos'] += 1
    (ROOT/'checks.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == '__main__':
    main()
