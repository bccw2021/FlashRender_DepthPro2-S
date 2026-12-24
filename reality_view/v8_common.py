"""Paths, clip manifests and data access for round eight."""
from v7_common import W,H,AV,V6,ROOT as V7,Rig,intrinsic,load as old
from pathlib import Path
import numpy as np
import json

ROOT=V7.parent/'mid_v8'
WEIGHTS=ROOT/'weights'


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def save(name,data):
    dst=ROOT/(name+'.json')
    dst.with_suffix('.partial').write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2))
    dst.with_suffix('.partial').replace(dst)


def write(path,**arrays):
    with path.with_suffix('.partial').open('wb') as f:np.savez(f,**arrays)
    path.with_suffix('.partial').replace(path)


def rigs():
    return {s['name']:Rig(s) for s in old('rigs') if s['split'] in ('external','test')}


def split(i):
    if i<88:return 'train'
    if 100<=i<116:return 'val'
    if 129<=i<157:return 'test'
    return 'buffer'
