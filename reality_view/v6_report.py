"""Build an offline HTML viewer with numeric tables and local, synchronous trajectories."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent / 'results/mid_v6'


def build():
    data = {k:json.loads((ROOT / (k + '.json')).read_text())
            for k in ('metrics','audit','checks','diagnosis','benchmark','media')}
    data['tracks'] = {}
    for name, meta in data['media'].items():
        tracks = json.loads((ROOT/'media'/(name+'.tracks.json')).read_text())['frames']
        assert len(tracks) == meta['frames']
        data['tracks'][name] = [[[round(v,4) for v in row] for row in frame] for frame in tracks]
    template = (BASE/'v6.html').read_text()
    assert template.count('/*EXPERIMENT*/') == 1
    blob = json.dumps(data, allow_nan=False, separators=(',',':')).replace('</', '<\\/')
    (ROOT/'index.html').write_text(template.replace('/*EXPERIMENT*/', blob))
    print(ROOT/'index.html')


if __name__ == '__main__':
    build()
