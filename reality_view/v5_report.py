"""Build an offline HTML viewer with numeric tables and local, synchronous trajectories."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent / 'results/mid_v5'


def build():
    data = {k:json.loads((ROOT / (k + '.json')).read_text())
            for k in ('metrics','road','checks','recheck','benchmark','media')}
    assert data['recheck']['frames'] == data['checks']['frames']
    assert data['recheck']['clips'] == len(data['media'])
    # The separate raw-logit diagnostic is not a comparison of deployed masks.
    data['metrics'].pop('audit', None)
    data['tracks'] = {}
    for name, meta in data['media'].items():
        tracks = json.loads((ROOT/'media'/(name+'.tracks.json')).read_text())['frames']
        assert len(tracks) == meta['frames']
        data['tracks'][name] = [[[round(v,4) for v in row] for row in frame] for frame in tracks]
    template = (BASE/'v5.html').read_text()
    assert template.count('/*EXPERIMENT*/') == 1
    blob = json.dumps(data, allow_nan=False, separators=(',',':')).replace('</', '<\\/')
    (ROOT/'index.html').write_text(template.replace('/*EXPERIMENT*/', blob))
    print(ROOT/'index.html')


if __name__ == '__main__':
    build()
