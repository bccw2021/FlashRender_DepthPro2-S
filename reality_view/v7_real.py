"""Causal target-time holdout. The current target camera is never a feature."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from v7_project import *


def example(rig,c,i):
    refs=sides(rig,c,i)
    t=rig.ts[c][i]
    j=rig.before(c,t-490_000_000,130_000_000)
    if j is None or refs is None:return None
    k,pose=rig.k[c],rig.poses[c][i]
    prior=historical(rig.get(c,j),k,pose)
    aux=[warp(rig.get(a,b),k,pose) for a,b,_ in refs]
    gaps=[int(t-rig.ts[c][j])]+[v[-1] for v in refs]
    assert 490_000_000<=gaps[0]<=620_000_000 and all(0<=a<=110_000_000 for a in gaps[1:])
    assert all(a!=c for a,_,_ in refs)
    x=encode(prior,aux,gaps)
    y=rig.get(c,i)[0]
    support=(aux[0][:,:,4]>0)|(aux[1][:,:,4]>0)
    name=f'{rig.name}_{c}_{i:04d}'
    assert np.isfinite(x).all()
    store_pair(name,x,y)
    return dict(id=name,scene=rig.name,split=rig.split,domain='real',cam=c,i=i,
                sources=[[c,j]]+[[a,b] for a,b,_ in refs],gaps=gaps,
                support=float(support.mean()),hole=float((support&(prior[:,:,4]==0)).mean()),
                target_hash=hashlib.sha256(y.tobytes()).hexdigest())


def main():
    rows=[]
    for scene in load('rigs'):
        rig=Rig(scene)
        for c in range(len(rig.cams)):rig.get(c,0)
        jobs=[(c,i) for c,cam in enumerate(rig.cams) for i in cam['key']]
        with ThreadPoolExecutor(max_workers=6) as pool:
            rec=[x for x in pool.map(lambda p:example(rig,*p),jobs) if x is not None]
        print(rig.name,rig.split,len(rec),np.mean([v['support'] for v in rec]),np.mean([v['hole'] for v in rec]))
        rows+=rec
    assert len({r['id'] for r in rows})==len(rows)
    save('real',rows)
    print('complete',len(rows))


if __name__=='__main__':main()
