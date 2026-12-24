"""Compute per-scene statistics at original resolution before any video encoding."""
import json
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from mid_report import measure
from v3_evaluate import ROOT,read,cases,METHODS

cv2.setNumThreads(1)


def hits(x,mask):
    return float(x[mask].mean()) if mask.any() else None


def scores(pred,ref,d,a,full):
    error=pred.astype('int16')-ref
    rgb_err=np.abs(error).mean(-1)
    hole=~a['valid']
    dt=np.abs(np.diff(error,axis=0)).mean(-1)
    stats=dict(hole=hits(rgb_err,hole),history=hits(rgb_err,a['history']),
               reveal=hits(rgb_err,d['occluded'].numpy()),hole_dt=hits(dt,hole[1:]|hole[:-1]),
               delta_mae=float(dt.mean()),mae=float(rgb_err.mean()))
    if full:
        parts=measure(pred,ref,np.ones_like(hole))
        stats.update({key:parts[key] for key in ('ssim','edge_f1','psnr')})
    if 'ghost' in d:
        zone=d['ghost'].numpy()&hole
        src=d['rotation'].numpy().astype('int16')
        ambiguous=np.abs(src-ref).mean(-1)<=25
        proxy=np.abs(src-pred).mean(-1)+5<rgb_err
        actor=d['actor'].numpy()
        stats.update(risk=hits(rgb_err,zone),copy=hits(proxy,zone&~ambiguous),
                     actor=hits(rgb_err,actor),actor_fill=hits(rgb_err,actor&hole),
                     risk_dt=hits(dt,zone[1:]|zone[:-1]))
    return stats


def compute(r):
    name=r['id']
    d=read(r)
    with np.load(ROOT/'eval'/(name+'.npz')) as data:
        a={k:data[k] for k in data.files}
    hole=~a['valid']
    meta=dict(name=name,frames=r['frames'],group=('cross' if 'actor' in d else 'avenue' if r['frames']==9
              else r['domain']),hole_count=int(hole.sum()),coverage=float(a['valid'].mean()),
              hist=hits(a['history'],hole),reject=hits(a['reject'],hole),methods={})
    if 'causal_prefix' in a:meta['prefix']=int(a['causal_prefix'])
    if 'ghost' in d:meta['risk_count']=int((d['ghost'].numpy()&hole).sum())
    if 'target' in d:
        for k in METHODS:
            if k in a:
                meta['methods'][k]=scores(a[k],d['target'].numpy(),d,a,k in ('v2','distill','control'))
    if 'no_history' in a:
        meta['hist_diff']=hits(np.abs(a['distill'].astype('int16')-a['no_history']).mean(-1),hole)
    for k in ('v2','distill'):
        meta[k+'_change']=hits(np.abs(np.diff(a[k].astype('int16'),axis=0)).mean(-1),hole[1:]&hole[:-1])
    print(name,round(meta['hist'],4),meta.get('prefix',''))
    return name,meta


def aggregate(rows):
    groups={}
    for name in ('cross','avenue','sim','road'):
        clips=[v for v in rows.values() if v['group']==name]
        group=dict(count=len(clips),stats={})
        for k in ('coverage','hist','reject','hist_diff','v2_change','distill_change'):
            vals=[v[k] for v in clips if k in v and v[k] is not None]
            if vals:group[k]=float(np.mean(vals))
        for method in clips[0]['methods']:
            batch=[r['methods'][method] for r in clips]
            group['stats'][method]={}
            for key in batch[0]:
                valid=[b[key] for b in batch if b[key] is not None]
                if valid:group['stats'][method][key]=float(np.mean(valid))
        if name in ('cross','avenue'):
            group['pairs']={}
            for key in ('hole','hole_dt','reveal')+(('risk','copy','actor_fill') if name=='cross' else ()):
                for other in ('v2','control','no_history','ungated','unsafe_planes'):
                    diff=np.array([v['methods']['distill'][key]-v['methods'][other][key] for v in clips
                                   if v['methods']['distill'][key] is not None])
                    rng=np.random.default_rng(915)
                    interval=np.percentile(rng.choice(diff,(5000,len(diff))).mean(1),[2.5,97.5])
                    group['pairs'][key+'_'+other]=dict(n=len(diff),wins=int((diff<0).sum()),
                                                        mean=float(diff.mean()),ci=interval.tolist())
        groups[name]=group
    return groups


if __name__=='__main__':
    short=[r for r in cases() if r['frames']==9]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=dict(pool.map(compute,short))
    for r in cases():
        if r['frames']>9:
            name,row=compute(r)
            rows[name]=row
    groups=aggregate(rows)
    (ROOT/'metrics.json').write_text(json.dumps(dict(groups=groups,rows=rows),indent=2,allow_nan=False))
    print('complete')

