"""Paired fixed-support RGB errors and identity continuity on visible instances."""
from concurrent.futures import ThreadPoolExecutor
import json
import csv
from scipy.optimize import linear_sum_assignment
import numpy as np
import cv2
from v3_metrics import hits
from v5_metrics import group
from v6_common import ROOT
from v6_evaluate import METHODS,cases,data
cv2.setNumThreads(1)


def track_metrics(d,a):
    gt=d['instances'].numpy()[:,1::2,1::2]
    pred=a['ids']
    cars=d['meta']['cars']
    visible=matched=switch=adjacent=0
    overlap=[]
    seen=[[] for _ in cars]
    vxerr=[]
    samples={}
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
                samples[f'{i}/{key}']=abs(actual-vx)
                sign.append(float(vx*actual>0))
    return dict(visible=visible,matched=matched,adjacent=adjacent,switches=switch,ious=overlap,
                vxerr=vxerr,samples=samples,direction=sign,assignments=seen)



def one(r):
    name=r['id']
    d=data(r)
    with np.load(ROOT/'eval'/(name+'.npz')) as a:
        h=~a['valid']
        record=dict(group=('confirm_'+r['group'] if name.startswith('confirm_') else
                           'blind_'+r['group'] if name.startswith('test_') else group(r)),
                    frames=len(h),coverage=float((~h).mean()),methods={},cloud=float((a['cloud']>0).mean()))
        if 'target' not in d:
            return name,record
        gt=d['target'].numpy()
        body=(d['target_instances'].numpy()>0 if 'target_instances' in d else
              d['actor'].numpy() if 'actor' in d else np.zeros_like(h))
        if r.get('cars'):
            tracking={}
            for key,prefix in [('v5','v5_'),('v6','')]:
                tracking[key]=track_metrics(d,dict(ids=a[prefix+'ids'],tracks=a[prefix+'tracks']))
            both=set(tracking['v5']['samples'])&set(tracking['v6']['samples'])
            for t in tracking.values():
                values=t.pop('samples')
                t['common']=[values[k] for k in sorted(both)]
            record['tracking']=tracking
        if 'exact' in d:
            m=d['labels'].numpy()[:,1::2,1::2]>=3
            z=d['exact'].numpy()[:,1::2,1::2].astype('float32')
            raw=d['z'].numpy()[:,1::2,1::2]
            corrected=5/a['corrected'].astype('float32')
            record['depth']={k:hits(np.abs(np.clip(v,.1,100)-z)/z,m&(z<50))
                             for k,v in [('raw',raw),('corrected',corrected)]}
        for method in METHODS:
            err=a[method].astype('int16')-gt
            mae=np.abs(err).mean(-1)
            dt=np.abs(np.diff(err,axis=0)).mean(-1)
            scores=dict(hole=hits(mae,h),dt=hits(dt,h[1:]|h[:-1]),body=hits(mae,h&body),
                        background=hits(mae,h&~body),global_mae=float(mae.mean()))
            if 'ghost' in d:scores['risk']=hits(mae,h&d['ghost'].numpy())
            if 'goal' in d:scores['all_vehicles']=hits(mae,h&(d['goal'].numpy()>=3))
            record['methods'][method]=scores
    return name,record


def mean(values):
    values=[a for a in values if a is not None]
    return float(np.mean(values)) if values else None


def summary(rows):
    result={}
    for g in sorted({r['group'] for r in rows.values()}):
        batch=[r for r in rows.values() if r['group']==g]
        stats=dict(n=len(batch),coverage=mean(r['coverage'] for r in batch),cloud=mean(r['cloud'] for r in batch),
                   methods={},paired={})
        result[g]=stats
        if 'tracking' in batch[0]:
            stats['tracking']={}
            for m in ('v5','v6'):
                t=[r['tracking'][m] for r in batch]
                sums={k:sum(d[k] for d in t) for k in ('visible','matched','adjacent','switches')}
                for field in ('vxerr','common','ious'):
                    a=[v for d in t for v in d[field]]
                    sums[field]=mean(a)
                    sums[field+'_n']=len(a)
                stats['tracking'][m]=sums
        if 'depth' in batch[0]:
            stats['depth']={k:mean(r['depth'][k] for r in batch) for k in ('raw','corrected')}
        if not batch[0]['methods']:continue
        for method in METHODS:
            avg={k:mean(r['methods'][method][k] for r in batch) for k in batch[0]['methods'][method]}
            stats['methods'][method]=avg
            if method=='v6':continue
            for k in ('body','hole','dt','background'):
                v=np.array([r['methods']['v6'][k]-r['methods'][method][k] for r in batch
                            if r['methods'][method][k] is not None])
                if not len(v):continue
                ci=None
                if len(v)>=8:
                    b=np.random.default_rng(26).choice(v,(5000,len(v))).mean(1)
                    ci=np.percentile(b,[2.5,97.5]).tolist()
                stats['paired'][method+'_'+k]=dict(n=len(v),diff=float(v.mean()),wins=int((v<0).sum()),ci=ci)
    return result


def main():
    clips=cases()
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows=dict(pool.map(one,[r for r in clips if r['frames']<=33]))
    for r in clips:
        if r['frames']>33:
            key,rec=one(r)
            rows[key]=rec
    groups=summary(rows)
    (ROOT/'metrics.json').write_text(json.dumps(dict(rows=rows,groups=groups),indent=2,allow_nan=False))
    records=[dict(id=k,group=r['group'],method=m,**metrics) for k,r in rows.items() for m,metrics in r['methods'].items()]
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    for g,s in groups.items():
        print(g,{m:[round(v.get(k) or 0,3) for k in ('hole','body','dt')] for m,v in s['methods'].items()})
        if g in ('new_multi','new_cross'):print(s['tracking'])
    print('complete')


if __name__=='__main__':main()
