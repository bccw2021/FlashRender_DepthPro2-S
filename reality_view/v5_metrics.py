"""Fixed test groups. Same RGB, edge and temporal definitions for every method."""
import csv
import json
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import linear_sum_assignment
from v3_metrics import scores,hits
from v5_evaluate import ROOT,METHODS,cases,data

cv2.setNumThreads(1)


def track_metrics(d,a):
    gt=d['instances'].numpy()[:,1::2,1::2]
    v4=d['v4_vel'][:,0,1::2,1::2].numpy()/8
    pred=a['ids']
    cars=d['meta']['cars']
    visible=matched=switch=adjacent=0
    overlap=[]
    seen=[[] for _ in cars]
    vxerr=[]
    baseline=[]
    sign=[]
    for i,g in enumerate(gt):
        truth=[k+1 for k in range(len(cars)) if (g==k+1).sum()>=32]
        visible+=len(truth)
        targets=np.unique(pred[i])
        targets=targets[targets>0]
        if not truth or not len(targets):continue
        matrix=np.zeros((len(truth),len(targets)))
        for j,key in enumerate(truth):
            mask=g==key
            for l,ident in enumerate(targets):
                found=pred[i]==ident
                matrix[j,l]=(mask&found).sum()/(mask|found).sum()
        for j,l in zip(*linear_sum_assignment(-matrix)):
            if matrix[j,l]<.30:continue
            matched+=1
            overlap.append(float(matrix[j,l]))
            key=truth[j]
            ident=targets[l]
            last=seen[key-1]
            if last and last[-1][0]==i-1:
                adjacent+=1
                switch+=int(last[-1][1]!=ident)
            last.append((i,int(ident)))
            track=a['tracks'][i]
            vx=float(track[track[:,0]==ident][0,4])
            actual=cars[key-1][0]
            if i>0:
                vxerr.append(abs(actual-vx))
                baseline.append(abs(actual-float(np.median(v4[i][g==key]))))
                sign.append(float(vx*actual>0))
    return dict(visible=visible,matched=matched,adjacent=adjacent,switches=switch,ious=overlap,
                vxerr=vxerr,baseline=baseline,direction=sign,assignments=seen)


def group(r):
    return r['group'] if r['id'].startswith('hold_') else (
        'cross' if r['id'].startswith('cross_') else 'avenue' if r['frames']==9 else r['domain'])


def one(r):
    name=r['id']
    d=data(r)
    with np.load(ROOT/'eval'/(name+'.npz')) as f:a={k:f[k] for k in f.files}
    hole=~a['valid']
    a['history']=a['age']>0
    old=a['age']>24
    result=dict(group=group(r),frames=len(hole),coverage=float(a['valid'].mean()),old_count=int(old.sum()),
                old=hits(old,hole),hist=hits(a['history'],hole),methods={})
    if 'cars' in r:result['tracking']=track_metrics(d,a)
    if 'target' in d:
        ref=d['target'].numpy()
        for key in METHODS:
            u=scores(a[key],ref,d,a,key in ('v4','v5','raw'))
            if 'target_instances' in d:
                u['body']=hits(np.abs(a[key].astype('int16')-ref).mean(-1),hole&(d['target_instances'].numpy()>0))
            u['older']=hits(np.abs(a[key].astype('int16')-ref).mean(-1),old)
            result['methods'][key]=u
    result['map_change']=hits(np.abs(a['v5'].astype('int16')-a['local']).mean(-1),hole)
    print(name,result['old_count'])
    return name,result


def groups(rows):
    out={}
    for g in sorted({r['group'] for r in rows.values()}):
        parts=[r for r in rows.values() if r['group']==g]
        stats=dict(count=len(parts),methods={},pairs={})
        for key in ('hist','old','map_change','coverage'):
            stats[key]=float(np.mean([a[key] for a in parts]))
        stats['old_count']=sum(a['old_count'] for a in parts)
        for method in parts[0]['methods']:
            batch=[r['methods'][method] for r in parts]
            stats['methods'][method]={k:float(np.mean([a[k] for a in batch if a.get(k) is not None]))
                for k in batch[0] if any(a.get(k) is not None for a in batch)}
            if method=='v5':continue
            for k in ('hole','hole_dt','risk','body','edge_f1','older'):
                diff=np.array([p['methods']['v5'][k]-p['methods'][method][k] for p in parts
                               if p['methods'][method].get(k) is not None])
                if not len(diff):continue
                ci=None
                if len(diff)>=8:
                    ci=np.percentile(np.random.default_rng(2026).choice(diff,size=(5000,len(diff))).mean(1),
                                     [2.5,97.5]).tolist()
                stats['pairs'][k+'_'+method]=dict(diff=float(diff.mean()),ci=ci,n=len(diff),
                    wins=int(((diff>0) if k=='edge_f1' else (diff<0)).sum()))
        if 'tracking' in parts[0]:
            t=[p['tracking'] for p in parts]
            stats['tracking']={k:sum(a[k] for a in t) for k in ('visible','matched','switches','adjacent')}
            for k in ('vxerr','baseline','direction','ious'):
                values=[x for a in t for x in a[k]]
                stats['tracking'][k]=float(np.mean(values)) if values else None
        out[g]=stats
    return out


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=dict(pool.map(one,[r for r in cases() if r['frames']<=33]))
    for r in cases():
        if r['frames']>33:
            name,rec=one(r)
            rows[name]=rec
    audit=json.loads((ROOT/'audit.json').read_text())
    real={k:{item:float(np.mean([r[k][item] for r in audit if r[k][item] is not None]))
             for item in ('hit','road','lower')} for k in ('v4','v5')}
    doc=dict(groups=groups(rows),rows=rows,audit=real)
    (ROOT/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False))
    flat=[dict(id=n,group=v['group'],method=k,history_fraction=v['hist'],over24=v['old'],**u)
          for n,v in rows.items() for k,u in (v['methods'] or {'v5':{}}).items()]
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        w.writeheader()
        w.writerows(flat)
    print('complete')
