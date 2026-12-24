"""Rescore V9, V10 and the V11 interventions with common camera poses and labels."""
import csv
from time import monotonic
import hashlib
import cv2
import torch
from v11_common import *
from v11_build import source,high_names,external
from v11_train import network
from v9_net import network as network9
from v9_evaluate import masks,measure,predict
cv2.setNumThreads(1)

METHODS=('v9','v10','nofit','nodetail','full')
COUNTS=('frames','holes','v9cover','v10cover','v11cover','dynamic')


def summarize(rows):
    out={k:sum(a[k] for a in rows) for k in COUNTS}
    out['clips']=len(rows)
    if 'den' in rows[0]:
        den={k:sum(a['den'][k] for a in rows) for k in rows[0]['den']}
        out['den']=den
        out['methods']={m:{k:sum(a['num'][m][k] for a in rows)/(3*n) if n else None for k,n in den.items()} for m in METHODS}
    return out


def inputs(key):
    with np.load(ROOT/'data'/(key+'.ref.npz')) as a:mem={'v9':a['m9'],'v10':a['m10']}
    with np.load(ROOT/'data'/(key+'.npz')) as a:mem.update(full=a['full'],nofit=a['nofit'])
    return source(key),mem


def score(key,base,mem,y):
    h=base[...,6]>0
    side=base[...,7]>0
    cover=lambda k:int((side|(mem[k][...,3]>0)).sum())
    out=dict(frames=len(h),holes=int(h.sum()),v9cover=cover('v9'),v10cover=cover('v10'),v11cover=cover('full'),
             dynamic=int((mem['full'][...,6]>0).sum()),sha256=hashlib.sha256(np.ascontiguousarray(y['full'])).hexdigest())
    if not key.startswith('high_'):
        with np.load(V8/'data'/(key+'.truth.npz')) as a:gt,body=a['target'],a['body']
        regions=masks(base,body,mem['full'])
        kernel=np.ones((7,7),'uint8')
        rim=np.stack([cv2.morphologyEx(frame.astype('uint8'),cv2.MORPH_GRADIENT,kernel) for frame in body])>0
        regions['rim']=rim&h
        out['den']={k:int(m.sum()) for k,m in regions.items()}
        out['den']['dt']=int((h[1:]|h[:-1]).sum())
        out['num']={k:measure(y[k],gt,regions) for k in METHODS}
    return out


@torch.inference_mode()
def evaluate(key):
    base,mem=inputs(key)
    y={}
    for k,net,m in [('v9',oldnet,'v9'),('v10',full.base,'v10'),('nofit',full,'nofit'),('nodetail',full.base,'full'),('full',full,'full')]:
        y[k]=predict(net,base,mem[m])
        locked=(mem[m][...,3]==0)&(base[...,7]==0)
        assert np.array_equal(y[k][locked],base[...,:3][locked])
    if key in ('high_log11','high_av2','long_001','test_001_crowd'):
        x,m=base[:8].copy(),mem['full'][:8].copy()
        x[4:]=0
        m[4:]=0
        assert np.array_equal(predict(full,x,m)[:4],y['full'][:4])
    result=score(key,base,mem,y)
    write(ROOT/'eval'/(key+'.npz'),**y)
    return result


if __name__=='__main__':
    full=network()
    oldnet=network9()
    start=monotonic()
    records={}
    todo={a['id']:a['split'] for a in jobs('test','confirm','long')}
    todo.update({k:('external' if external(k) else 'prior' if k.startswith('high_log') else 'real') for k in high_names()})
    for i,(key,split) in enumerate(todo.items()):
        records[key]=dict(split=split,**evaluate(key))
        if i%10==0 or key.startswith('high_'):print(key,round(monotonic()-start,2))
    groups={k:summarize([v for v in records.values() if v['split']==k]) for k in dict.fromkeys(todo.values())}
    save('metrics',dict(groups=groups,rows=records))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        fields=['all','hole','body','rim','vacated','dt']
        writer.writerow(['scene','method','frames',*fields])
        for key,a in records.items():
            if 'num' not in a:continue
            for m,d in summarize([a])['methods'].items():writer.writerow([key,m,a['frames']]+[d[k] for k in fields])
    print('complete')
