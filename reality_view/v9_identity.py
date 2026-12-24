"""Adjacent front-camera label pairs. Use the same overlap gate as v9_detection."""
from collections import Counter
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ThreadPoolExecutor
import torch
from v6_data import render
from v9_common import *


def match(gt,pred):
    g=np.flatnonzero(np.bincount(gt.ravel())>=12)
    g=g[g>0]
    p=np.unique(pred[pred>0])
    pairs={}
    if len(g) and len(p):
        n=int(p.max())+1
        grid=np.bincount((gt.astype(np.int64)*n+pred).ravel(),minlength=n*(1+int(gt.max()))).reshape(-1,n)
        both=grid[np.ix_(g,p)]
        union=grid[g].sum(1)[:,None]+grid[:,p].sum(0)[None]-both
        iou=both/union
        pairs={g[i]:p[j] for i,j in zip(*linear_sum_assignment(-iou)) if iou[i,j]>=.30}
    return set(g),pairs


def compare(seq):
    s=Counter(frames=0,labels=0,matches=0,pairs=0,both=0,same=0)
    prev,old=set(),{}
    for gt,ids in seq:
        visible,cur=match(gt,ids)
        s.update(frames=1,labels=len(visible),matches=len(cur),pairs=len(visible&prev),
                 both=len(old.keys()&cur.keys()),same=sum(old[k]==cur[k] for k in old.keys()&cur.keys()))
        prev,old=visible,cur
    return {k:int(v) for k,v in s.items()}


def av2():
    rows=sorted((r for r in load('labels')['rows'] if r['split']=='test' and r['c']==0),key=lambda a:a['n'])
    assert [r['n'] for r in rows]==list(range(129,157))
    with np.load(ROOT/'data/high_av2.npz') as a:ids=a['ids']
    pairs=[]
    for r in rows:
        with np.load(ROOT/'labels'/(r['key']+'.npz')) as a:pairs.append((a['ids'],ids[r['i']]))
    return compare(pairs)


def sequence(r):
    key=r['id']
    with np.load(ROOT/'data'/(key+'.npz')) as a:ids=a['ids']
    if r['split']=='long':
        rgb,_,_,gt=render(r,0,0)
        with np.load(V8/'data'/(key+'.src.npz')) as a:assert np.array_equal(a['rgb'][:,0],rgb)
    else:
        d=torch.load(V6/'data'/(key+'.pt'),mmap=True,weights_only=True)
        gt=d['instances'].numpy()
    assert len(ids)==len(gt)==r['frames']
    return key,dict(split=r['split'],**compare(zip(gt[:,1::2,1::2],ids)))


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=dict(pool.map(sequence,jobs('test','confirm','long')))
    groups={'av2':av2()}
    for k in ('test','confirm','long'):
        groups[k]={q:sum(v[q] for v in rows.values() if v['split']==k) for q in groups['av2']}
    save('identity',dict(groups=groups,rows=rows))
    print('complete',groups)
