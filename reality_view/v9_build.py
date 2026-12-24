"""Cache source-only geometry independently from color and object labels."""
from time import monotonic
from v9_engine import models,Engine,items,real_views
from v9_common import *
import torch


def high(name,rig):
    with np.load(V7/'eval'/('high_'+name+'.npz')) as a:
        return a['holes']


def cache(name,sequence,hole,variants):
    dest=ROOT/'data'/(name+'.npz')
    if dest.exists() and dest.with_suffix('.json').exists():return
    engine=Engine(nets)
    history=[]
    ids=[]
    det=[]
    for i in range(len(hole)):
        t,v=sequence(i)
        result,mask,mapping,tracks=engine.step(t,v,hole[i],variants)
        history.append(torch.stack(list(result.values())))
        ids.append(np.r_[np.int32(0),mapping][mask])
        det.append([np.asarray(row,dtype=float).tolist() for row in tracks])
    mem=torch.stack(history).cpu().numpy()
    assert not (mem[...,3].astype(bool)&~hole[:,None]).any()
    assert not mem[:2,...,3].any()
    write(dest,ids=np.stack(ids),**{k:mem[:,j] for j,k in enumerate(variants)})
    save('data/'+name,det)


if __name__=='__main__':
    nets=models()
    start=monotonic()
    variants=('full','static','unfiltered')
    for i,r in enumerate(jobs('train','val','test','confirm','long')):
        a=sensors(r)
        cache(r['id'],lambda j:items(r,a,j),a['hole'],variants if r['split'] not in ('train','val') else ('full',))
        if i%20==0:print(i,r['id'],round(monotonic()-start,1))
    for key,rig in rigs().items():
        cache('high_'+key,lambda j:real_views(rig,j),high(key,rig),variants)
        print(key,round(monotonic()-start,1))
    print('complete')
