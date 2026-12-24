"""Held-out high-view tests with fixed masks, causal ablations and depth checks."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import csv
import hashlib
from v8_build import accumulate
from v8_net import *
from v7_net import byte

METHODS=('v6','v7','photo','no_memory','no_align','learned','v8')


def masks(x,body):
    h=x[...,6]>0
    s=x[...,7]>0
    m=x[...,11]>0
    assert not ((m|s)&~h).any()
    return dict(all=np.ones_like(h),hole=h,body=h&body,new=m&~s,side=s,memory=m,union=m|s)


def score(y,gt,regions):
    err=y.astype('int16')-gt
    d=np.abs(err).sum(-1)
    result={k:int(d[mask].sum()) for k,mask in regions.items()}
    h=regions['hole']
    result['dt']=int(np.abs(np.diff(err,axis=0))[h[1:]|h[:-1]].sum())
    return result


def agreement(z,gt,m):
    valid=m&(gt>0)&np.isfinite(gt)&(gt<=80.)
    s=z[valid].astype('float64')
    t=gt[valid].astype('float64')
    return dict(n=len(s),good=int((np.maximum(s/t,t/s)<1.25).sum()),sum_rel=float(np.abs(1-s/t).sum()))


def summarize(rows):
    den={k:sum(r['den'][k] for r in rows) for k in rows[0]['den']}
    values={m:{k:sum(r['sums'][m][k] for r in rows)/(3*d) if d else None for k,d in den.items()} for m in METHODS}
    checks={}
    for k in rows[0]['depth']:
        num={j:sum(r['depth'][k][j] for r in rows) for j in ('n','good','sum_rel')}
        checks[k]=dict(n=num['n'],delta=num['good']/max(1,num['n']),absrel=num['sum_rel']/max(1,num['n']))
    return dict(n=sum(r['n'] for r in rows),clips=len(rows),den=den,methods=values,
                c7=den['side']/den['hole'],c8=den['union']/den['hole'],depth=checks,
                raw= sum(r['raw'] for r in rows)/den['hole'])


def prepare(r):
    key=r['id']
    x=np.load(ROOT/'data'/(key+'.x.npy'))
    with np.load(ROOT/'data'/(key+'.src.npz')) as t:
        a=dict(t)
    raw,z=accumulate((r,a,a.pop('z').astype('float32')))
    assert np.array_equal(x[...,:8],raw[...,:8])
    return x,raw,z


def run(net,arr):
    return np.concatenate([byte(infer(net,arr[i:i+8],arr[i-1] if i else None)[0]) for i in range(0,len(arr),8)])


@torch.inference_mode()
def evaluate(r,x,raw,z):
    key=r['id']
    no=x.copy()
    no[...,8:]=0
    def blend(y,feat):
        return inject(y,feat[...,8:11],(feat[...,7]==0)&(feat[...,11]>0))
    learned=run(time_net,x)
    preds=dict(v6=x[...,:3],v7=x[...,3:6],photo=blend(run(photo,x),x),no_memory=run(time_net,no),
               no_align=blend(run(time_net,raw),raw),learned=learned,v8=blend(learned,x))
    if key in ('test_001_dual','confirm_000_dual','long_000','long_013'):
        # Same batch size, future images perturbed without changing any prior inputs.
        altered=x.copy()
        altered[5:]=0
        assert np.array_equal(blend(run(time_net,altered[:8]),altered[:8])[:5],preds['v8'][:5])
    for k,out in preds.items():
        valid=raw if k=='no_align' else no if k in ('v7','no_memory') else x
        locked=(valid[...,7]==0)&(valid[...,11]==0)
        assert np.array_equal(out[locked],preds['v6'][locked])
    write(ROOT/'eval'/(key+'.npz'),**preds)
    with np.load(ROOT/'data'/(key+'.truth.npz')) as gt:
        target,body,goal=gt['target'],gt['body'],gt['goal_z']
    regions=masks(x,body)
    h=regions['hole']
    den={k:int(mask.sum()) for k,mask in regions.items()}
    den['dt']=int((h[1:]|h[:-1]).sum())
    sums={k:score(y,target,regions) for k,y in preds.items()}
    d=np.load(ROOT/'data'/(key+'.depth.npy'))
    common=regions['memory']&(raw[...,11]>0)
    checks=dict(raw=agreement(z,goal,common),corrected=agreement(d,goal,common),new=agreement(d,goal,regions['new']))
    return dict(n=len(x),split=r['split'],group=r['group'],den=den,sums=sums,depth=checks,
                raw=int(((raw[...,7]>0)|(raw[...,11]>0)).sum()),
                sha256=hashlib.sha256(preds['v8'].tobytes()).hexdigest())


if __name__=='__main__':
    photo=network('photo')
    time_net=network('temporal')
    groups=('test','confirm','long')
    jobs=sum((dataset(k) for k in groups),[])
    records={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        queue=deque(pool.submit(prepare,r) for r in jobs[:4])
        for i,r in enumerate(jobs):
            data=queue.popleft().result()
            if i+4<len(jobs):queue.append(pool.submit(prepare,jobs[i+4]))
            records[r['id']]=evaluate(r,*data)
            if i%10==0:print(i,r['id'])
    summary={k:summarize([v for v in records.values() if v['split']==k]) for k in groups}
    save('metrics',dict(groups=summary,rows=records))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,['id','method','frames','c7','c8','all','hole','body','dt','new','side','memory','union'])
        w.writeheader()
        for key,r in records.items():
            a=summarize([r])
            for k,v in a['methods'].items():
                w.writerow(dict(id=key,method=k,frames=r['n'],c7=a['c7'],c8=a['c8'],**v))
    for k,s in summary.items():
        print(k,s['n'],round(s['c7'],3),round(s['c8'],3))
        for m,v in s['methods'].items():print(m,[round(v[j],3) for j in ('hole','body','dt','new')])
    print('complete')
