"""Held-out pose references, excluded from optimization and model selection."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from v2_data import ROOT, records, read, camera
from mid_reference import HEIGHTS, ANGLES, match, signature


def build(r):
    out=ROOT/'templates'/(r['id']+'.npy')
    d=read(r)
    templates=[]
    for a in ANGLES:
        row=[]
        for h in HEIGHTS:
            video,_=camera(r,h,a)
            if (a,h)==(0,0):assert np.array_equal(video,d['src'].numpy())
            if (a,h)==(10,1.5):assert np.array_equal(video,d['target'].numpy())
            row.append(signature(video))
        templates.append(row)
    t=np.stack(templates)
    m=match(t,d['target'].numpy())
    assert m['height']==1.5 and m['angle']==10 and m['corr']>.999
    np.save(out,t)
    return r['id'],m['corr']


if __name__=='__main__':
    (ROOT/'templates').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for pair in pool.map(build,[r for r in records() if r['split']=='test']):print(pair)

