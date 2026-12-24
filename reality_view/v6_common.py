from pathlib import Path
import json
import torch

ROOT=Path(__file__).resolve().parents[1]/'results/mid_v6'
V5=ROOT.parent/'mid_v5'
OUT=ROOT/'weights'


def manifest(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def dataset(split):
    return [r for r in manifest('data') if r['split']==split]


def realset(split):
    return [r for r in json.loads((V5/'real.json').read_text())+manifest('real') if r['split']==split]


def read(r):
    if 'cars' in r:
        path=ROOT/'data'
    else:
        path=(ROOT if r['id'].startswith('trip_') else V5)/'real'
    d=torch.load(path/(r['id']+'.pt'),weights_only=True,mmap=True)
    assert d['meta']==r
    return d
