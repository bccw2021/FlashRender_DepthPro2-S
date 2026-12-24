"""Offline audit of the 112-step pilot, its saved checkpoint, test clips and report."""
import argparse
from collections import Counter
import hashlib
import json

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from adapter import GeometryAdapter, inject_target
from mid_data import DIR, DELTA
from mid_reference import match

cv2.setNumThreads(1)
torch.set_num_threads(2)


def verify(path):
    manifest = DIR / 'pairs.json'
    records = json.loads(manifest.read_text())
    assert len(records) == len({r['group'] for r in records}) == len({r['source_sha256'] for r in records}) == 139
    by_name = {r['id']:r for r in records}
    assert len(by_name) == 139
    report = json.loads((path/'metrics.json').read_text())
    cfg = report['config']
    history = report['history']
    assert history[-1]['event'] == 'finished'
    train = [r for r in history if r['event']=='train']
    assert [r['step'] for r in train] == list(range(1,113))
    assert Counter(t['id'] for t in train) == Counter(r['id'] for r in records if r['split']=='train')
    assert all(np.isfinite([t['mse'],t['grad'],t['res_rms']]).all() for t in train)
    val = [r for r in history if r['event']=='val']
    assert all(by_name[n]['split']=='val' for v in val for n in v['examples'])
    assert min(val[1:], key=lambda r:r['mean'])['step'] == cfg['step']
    best = path/'best.pt'
    assert hashlib.sha256(best.read_bytes()).hexdigest() == cfg['checkpoint_sha256']
    state = torch.load(best, weights_only=True, map_location='cpu')
    export = load_file(path/'geometry_adapter.safetensors')
    assert export.keys()==state['adapter'].keys() and all(torch.equal(v,export[k]) for k,v in state['adapter'].items())
    assert state['step']==cfg['step'] and state['manifest']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    sample = torch.load(DIR/'pairs/city.pt',mmap=True,map_location='cpu',weights_only=True)
    assert np.allclose(sample['src_pose'].numpy() @ DELTA, sample['tgt_pose'].numpy())
    x = torch.randn(1,2496,1536)
    net = GeometryAdapter().eval()
    taps = sample['taps'].float().unsqueeze(1).unbind(0)
    args = (taps,sample['uv'][None],sample['z_target'][None])
    with torch.no_grad():
        assert torch.equal(x,inject_target(x,net(*args)))
        net.load_state_dict(state['adapter'],strict=True)
        change = net(*args)
        assert torch.isfinite(change).all() and change.abs().max()>0
        y = inject_target(x,change)
        assert torch.equal(x[:,1248:],y[:,1248:]) and not torch.equal(x[:,:1248],y[:,:1248])
    tests = [r for r in records if r['split']=='test']
    assert len(tests)==13
    for rec in tests:
        name = rec['id']
        with np.load(path/'eval'/(name+'.npz')) as a:
            assert not np.array_equal(a['base'],a['adapted'])
            assert not np.array_equal(a['shifted'],a['adapted'])
            if rec['domain']=='sim':
                m = match(np.load(DIR/'templates'/(name+'.npy')),a['target'])
                assert (m['height'],m['angle'])==(1.5,10.)
            for key in ['base','adapted','shifted']:
                error = np.abs(a[key].astype('int16')-a['target'])
                if rec['domain']=='road':
                    error = error[a['valid']]
                assert abs(float(error.mean())-report['metrics'][name][key]['mae']) < .001
    movies = list((path/'media').glob('*.mp4')) + list((path/'full').glob('*.mp4'))
    for item in movies:
        cap = cv2.VideoCapture(str(item))
        n = {'sim_reel':90,'road_reel':27}.get(item.stem,9)
        slow = item.parent.name=='media' and not item.stem.endswith(('_raw','_combined'))
        assert abs(cap.get(cv2.CAP_PROP_FPS)-(4 if slow else 20)) < .01, item
        for _ in range(n):
            ok,frame = cap.read()
            assert ok and frame.std()>1, item
        assert not cap.read()[0], item
        cap.release()
    assert len(movies)>=28
    print('PASS: splits, all training steps, best checkpoint, target-only injection, 13 held-out clips, 39 metrics,', len(movies), 'videos')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='mid_v1')
    verify(DIR/parser.parse_args().run)

