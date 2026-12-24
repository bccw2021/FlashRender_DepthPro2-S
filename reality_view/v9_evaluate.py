"""Re-score V8 and intervention variants on the same full-resolution target masks."""
import csv
from time import monotonic
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import torch
from v9_net import *
from v7_net import byte

METHODS=('v7','v8','static','unfiltered','full')


def masks(base,body,mem):
    h=base[...,6]>0
    left=np.zeros_like(body)
    for j in (1,2,3):left[j:]|=body[:-j]&~body[j:]
    return dict(all=np.ones_like(h),hole=h,body=h&body,vacated=h&left,
                projected=h&(mem[...,6]>0),overlap=h&(mem[...,6]>0)&body)


def measure(y,gt,regions):
    err=y.astype('int16')-gt
    d=abs(err).sum(-1)
    h=regions['hole']
    out={k:int(d[m].sum()) for k,m in regions.items()}
    out['dt']=int(abs(np.diff(err,axis=0))[h[1:]|h[:-1]].sum())
    return out


def summarize(rows):
    den={k:sum(r['den'][k] for r in rows) for k in rows[0]['den']}
    sums={k:sum(r[k] for r in rows) for k in ['holes','v8cover','v9cover','dynamic','frames']}
    values={m:{k:sum(r['num'][m][k] for r in rows)/(3*v) if v else None for k,v in den.items()} for m in METHODS}
    return dict(**sums,clips=len(rows),den=den,methods=values)


def cache(name):
    with np.load(ROOT/'data'/(name+'.npz')) as a:mem={k:a[k] for k in ['full','static','unfiltered']}
    base=source(name)
    return name,base,mem


@torch.inference_mode()
def predict(net,base,mem):
    y=[]
    prev=None
    for j in range(0,len(base),8):
        x=concat_features(base[j:j+8],mem[j:j+8])
        y.append(byte(infer(net,x,prev)))
        prev=x[-1]
    return np.concatenate(y)


def evaluate(name,base,mem):
    real=name.startswith('high_')
    pred={k:predict(net,base,a) for k,a in mem.items()}
    if name in ['long_001','confirm_000_dual','test_001_crowd','high_av2']:
        b=base[:8].copy()
        b[4:]=0
        m=mem['full'][:8].copy()
        m[4:]=0
        assert np.array_equal(predict(net,b,m)[:4],pred['full'][:4])
    write(ROOT/'eval'/(name+'.npz'),**pred)
    h=base[...,6]>0
    side=base[...,7]>0
    for k,y in pred.items():
        locked=~(side|(mem[k][...,3]>0))
        assert np.array_equal(y[locked],base[...,:3][locked])
    m=mem['full']
    with np.load(V8/'eval'/(name+'.npz')) as a:
        pred['v8']=a['v8']
        oldmask=a['count']>0 if real else np.load(V8/'data'/(name+'.x.npy'),mmap_mode='r')[...,11]>0
    rec=dict(frames=len(h),holes=int(h.sum()),v8cover=int((side|oldmask).sum()),
             v9cover=int((side|(m[...,3]>0)).sum()),dynamic=int((m[...,6]>0).sum()),
             sha256=hashlib.sha256(pred['full'].tobytes()).hexdigest())
    if real:return rec
    pred['v7']=base[...,3:6]
    with np.load(V8/'data'/(name+'.truth.npz')) as a:
        gt,body=a['target'],a['body']
    regions=masks(base,body,m)
    rec['den']={k:int(v.sum()) for k,v in regions.items()}
    rec['den']['dt']=int((h[1:]|h[:-1]).sum())
    rec['num']={k:measure(y,gt,regions) for k,y in pred.items()}
    return rec


if __name__=='__main__':
    net=network()
    splits=['test','confirm','long']
    todo={r['id']:r['split'] for r in jobs(*splits)}
    todo.update({'high_'+r['name']:'real' for r in load8('high')})
    keys=list(todo)
    records={}
    start=monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=deque(pool.submit(cache,k) for k in keys[:2])
        for i,name in enumerate(keys):
            value=future.popleft().result()
            if i+2<len(keys):future.append(pool.submit(cache,keys[i+2]))
            records[name]=dict(split=todo[name],**evaluate(*value))
            if i%10==0:print(i,name,round(monotonic()-start,1))
    groups={k:summarize([a for a in records.values() if a['split']==k]) for k in splits}
    high={k:v for k,v in records.items() if v['split']=='real'}
    save('metrics',dict(groups=groups,high=high,rows=records))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,['id','method','frames','all','hole','body','vacated','dt','projected','overlap'])
        writer.writeheader()
        for name,r in records.items():
            if r['split']=='real':continue
            for key,s in summarize([r])['methods'].items():
                writer.writerow(dict(id=name,method=key,frames=r['frames'],**s))
    for k,a in groups.items():
        print(k,'body vacated dt hole projected')
        for m,s in a['methods'].items():print(m,[round(s[j],4) for j in ('body','vacated','dt','hole','projected')])
    print('complete')
