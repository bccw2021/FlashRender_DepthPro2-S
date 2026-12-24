"""Round nine writes only to its own results directory."""
from v8_common import W,H,Rig,AV,V6,V7,ROOT as V8,load as load8,old,write,rigs,split
from pathlib import Path
import numpy as np
import json

ROOT=V8.parent/'mid_v9'
WEIGHTS=ROOT/'weights'


def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def save(name,data):
    dst=ROOT/(name+'.json')
    dst.with_suffix('.partial').write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2))
    dst.with_suffix('.partial').replace(dst)


def jobs(*names):
    return [r for r in load8('schedule') if r['split'] in names]


def sensors(r):
    with np.load(V8/'data'/(r['id']+'.src.npz')) as a:return dict(a)


def realkey(r):
    return 'av_%03d_%d'%(r['n'],r['c'])
