"""Frozen RGB and scene motion evaluation. Reuse V3 definitions and compare per seed."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from v3_metrics import hits,scores
from v4_evaluate import ROOT,cases,read,METHODS
cv2.setNumThreads(1)


def masks(labels,hole):
    def expand(mask,n):
        return np.stack([cv2.dilate(f.astype('uint8'),np.ones((n,n),'uint8'))>0 for f in mask])
    cars=(labels==3)|(labels==4)
    return {k:mask&hole&(labels!=255) for k,mask in [
        ('lights',expand(labels==1,3)),('lanes',expand(labels==2,3)),
        ('borders',expand(cars,7)&expand(~cars,7)),('cars',cars)]}


def evaluate(r):
    name=r['id']
    with np.load(ROOT/'eval'/(name+'.npz')) as z:
        a={k:z[k] for k in z.files}
    d=read(r)
    hole=~a['valid']
    group='cross' if 'actor' in d else 'avenue' if r['frames']==9 else r['domain']
    out=dict(name=name,group=group,frames=len(hole),methods={},coverage=float(a['valid'].mean()),
             hist=hits(a['age']>0,hole),deep=hits(a['age']>8,hole))
    if 'prefix' in a:out['prefix']=int(a['prefix'])
    regions={}
    a['history']=a['age']>0
    if r['frames']==9:
        with np.load(ROOT/'labels'/(name+'.npz')) as labels:
            assert labels['hash'].item()==r['source_sha256']
            m=labels['source']
            regions=masks(labels['target'],hole)
            out['counts']={k:int(x.sum()) for k,x in regions.items()}
            actual=(m==3)|(m==4)
            pred=(a['vehicle']>=128)&(m!=255)
            vel=(a['velocity'].astype('float32')-labels['velocity'])/8
            axis=np.abs(vel).mean(3)
            out.update(iou=float((actual&pred).sum()/(actual|pred).sum()),axis=hits(axis,actual),
                       xerr=hits(np.abs(vel[:,:,:,0]),actual),zerr=hits(np.abs(vel[:,:,:,1]),actual))
            if group=='cross':
                pred_vx=a['velocity'][...,0]
                out['lateral']=hits(np.abs(vel[:,:,:,0]),m==4)
                out['direction']=hits((pred_vx.astype('float32')*r['velocity']>0)&pred,m==4)
    if 'target' in d:
        ref=d['target'].numpy()
        for k in METHODS:
            if k not in a:continue
            stats=scores(a[k],ref,d,a,k in ('v2','v3','v4'))
            err=np.abs(a[k].astype('int16')-ref).mean(-1)
            stats.update({key:hits(err,m) for key,m in regions.items()})
            out['methods'][k]=stats
    for key in ('v2','v3','v4'):
        out[key+'_change']=hits(np.abs(np.diff(a[key].astype('int16'),axis=0)).mean(-1),hole[1:]&hole[:-1])
    if 'short' in a:
        out['long_diff']=hits(np.abs(a['v4'].astype('int16')-a['short']).mean(-1),hole)
    print(name,group,round(out['hist'],3))
    return name,out


def mean(rows):
    return {k:float(np.mean([r[k] for r in rows if r.get(k) is not None]))
            for k in rows[0] if any(r.get(k) is not None for r in rows)}


def summarize(rows):
    groups={}
    for group in ['cross','avenue','sim','road']:
        batch=[v for v in rows.values() if v['group']==group]
        stats=mean([{k:v for k,v in x.items() if isinstance(v,float)} for x in batch])
        methods={k:mean([v['methods'][k] for v in batch]) for k in batch[0]['methods']}
        pairs={}
        if methods:
            for k in methods:
                if k=='v4':continue
                for key in ('hole','risk','copy','actor_fill','hole_dt','borders','lights','lanes','edge_f1'):
                    delta=[v['methods']['v4'][key]-v['methods'][k][key] for v in batch
                           if v['methods'][k].get(key) is not None]
                    if not delta:continue
                    rng=np.random.default_rng(9219)
                    delta=np.asarray(delta)
                    ci=np.percentile(rng.choice(delta,(5000,len(delta))).mean(1),[2.5,97.5]) if len(delta)>=8 else None
                    pairs[key+'_'+k]=dict(diff=float(delta.mean()),wins=int(((delta>0) if key=='edge_f1'
                         else (delta<0)).sum()),n=len(delta),ci=ci.tolist() if ci is not None else None)
        groups[group]=dict(count=len(batch),stats=methods,pairs=pairs,**stats)
    return groups


if __name__=='__main__':
    rows={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows.update(pool.map(evaluate,[r for r in cases() if r['frames']==9]))
    for r in cases():
        if r['frames']>9:
            name,row=evaluate(r)
            rows[name]=row
    results=dict(groups=summarize(rows),rows=rows)
    (ROOT/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    flat=[dict(clip=name,group=r['group'],method=k,iou=r.get('iou'),axis_mae=r.get('axis'),
               frame_change=r.get(k+'_change'),**v) for name,r in rows.items()
          for k,v in (r['methods'] or {'v2':{},'v3':{},'v4':{}}).items()]
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        writer.writeheader()
        writer.writerows(flat)
    print('complete')
