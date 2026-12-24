"""Locked held-out masks for high views. All quantitative errors use uncompressed RGB."""
import csv
import hashlib
from collections import Counter
from time import monotonic
import torch
from v10_common import *
from v10_train import network
from v10_build import source,high_names
from v9_evaluate import masks,measure,predict
from v9_net import network as net9
from v9_identity import compare
from v9_engine import CameraNet,models,real_views
from v9_tracks import Tracker,table

METHODS=('v8','v9','short','static','head9','full')


def summarize(rows):
    out={k:sum(a[k] for a in rows) for k in ('frames','holes','v8cover','v9cover','shortcover','v10cover','dynamic')}
    out['clips']=len(rows)
    if 'den' in rows[0]:
        den={k:sum(a['den'][k] for a in rows) for k in rows[0]['den']}
        out['den']=den
        out['methods']={m:{k:sum(a['num'][m][k] for a in rows)/(3*n) if n else None for k,n in den.items()} for m in METHODS}
    return out


def score(key,base,mem,y,old8,old9):
    holes=base[...,6]>0
    side=base[...,7]>0
    n=int(holes.sum())
    count=lambda valid:int((valid|side).sum())
    out=dict(holes=n,frames=len(holes),v8cover=count(old8),v9cover=count(old9),shortcover=count(mem['short'][...,3]>0),
             v10cover=count(mem['full'][...,3]>0),dynamic=int((mem['full'][...,6]>0).sum()),
             sha256=hashlib.sha256(np.ascontiguousarray(y['full'])).hexdigest())
    if not key.startswith('high_'):
        with np.load(V8/'data'/(key+'.truth.npz')) as a:gt,body=a['target'],a['body']
        regions=masks(base,body,mem['full'])
        regions['added']=(mem['full'][...,3]>0)&~(old8|side)
        out['den']={k:int(m.sum()) for k,m in regions.items()}
        out['den']['dt']=int((holes[1:]|holes[:-1]).sum())
        out['num']={k:measure(y[k],gt,regions) for k in METHODS}
    return out


def references(key):
    if key.startswith('high_log'):
        with np.load(ROOT/'data'/(key+'.ref.npz')) as a:
            return a['v8'],a['count']>0,a['m9']
    with np.load(V8/'eval'/(key+'.npz')) as a:
        oldmask=a['count']>0 if key.startswith('high_') else np.load(V8/'data'/(key+'.x.npy'),mmap_mode='r')[...,11]>0
        rgb=a['v8']
    with np.load(V9/'data'/(key+'.npz')) as a:return rgb,oldmask,a['full']


@torch.inference_mode()
def evaluate(key):
    base=source(key)
    y8,m8,m9=references(key)
    with np.load(ROOT/'data'/(key+'.npz')) as a:mem={k:a[k] for k in ('short','static','full')}
    y={k:predict(net,base,v) for k,v in mem.items()}
    y['head9']=predict(prev,base,mem['full'])
    y['v8']=y8
    if key.startswith('high_log'):y['v9']=predict(prev,base,m9)
    else:
        with np.load(V9/'eval'/(key+'.npz')) as a:y['v9']=a['full']
        if key in ('long_001','high_av2'):assert np.array_equal(predict(prev,base,m9),y['v9'])
    if key in ('high_log06','high_av2','long_001','test_001_crowd'):
        x,m=base[:8].copy(),mem['full'][:8].copy()
        x[4:]=0
        m[4:]=0
        assert np.array_equal(predict(net,x,m)[:4],y['full'][:4])
    for mode,m in mem.items():
        locked=(m[...,3]==0)&(base[...,7]==0)
        assert np.array_equal(y[mode][locked],base[...,:3][locked])
    result=score(key,base,mem,y,m8,m9[...,3]>0)
    write(ROOT/'eval'/(key+'.npz'),**y)
    return result


@torch.inference_mode()
def tracking():
    cams=cameras()
    labels=load('labels')['rows']
    stats={}
    for name,rig in cams.items():
        if name!='av2' and rig.split not in ('test','extra'):continue
        rows=sorted([r for r in labels if r['rig']==name and r['c']==0 and r['group'] in ('test','extra','legacy_test')],key=lambda r:r['n'])
        assert rows and all(a['n']<b['n'] for a,b in zip(rows,rows[1:]))
        key='high_'+name
        if name=='av2':
            with np.load(V9/'data'/(key+'.npz')) as a:old_ids=a['ids']
        else:
            # Replay the frozen V9 vehicle head on these new cameras.
            front=CameraNet(*models())
            tracker=Tracker()
            old_ids=[]
            for i in range(len(rig.ts[0])):
                stamp,v=real_views(rig,i)
                _,_,p=front.step(v)
                mask,tracks=tracker.update(p,v,stamp)
                ids,tables=table(mask,tracks,v,stamp)
                lookup=np.array([0]+[q[0] for q in tables[0].values()],np.int32)
                old_ids.append(lookup[ids[0]])
            old_ids=np.stack(old_ids)
            write(ROOT/'eval'/(key+'.old.npz'),ids=old_ids)
        with np.load(ROOT/'data'/(key+'.npz')) as a:new_ids=a['ids']
        data=[(targets(r)[0],r['i']) for r in rows]
        stats[name]={k:compare([(gt,ids[i]) for gt,i in data]) for k,ids in [('v9',old_ids),('full',new_ids)]}
    stats['new']={k:dict(sum([Counter(v[k]) for n,v in stats.items() if n!='av2'],Counter())) for k in ['v9','full']}
    save('identity',stats)
    print('identity',stats['new'])


if __name__=='__main__':
    net=network()
    prev=net9()
    start=monotonic()
    records={}
    todo={a['id']:a['split'] for a in jobs('test','confirm','long')}
    todo.update({k:('new' if k.startswith('high_log') else 'real') for k in high_names()})
    for i,(key,split) in enumerate(todo.items()):
        records[key]=dict(split=split,**evaluate(key))
        if i%10==0 or key.startswith('high_'):print(key,round(monotonic()-start,2))
    groups={k:summarize([v for v in records.values() if v['split']==k]) for k in dict.fromkeys(todo.values())}
    save('metrics',dict(groups=groups,rows=records))
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scene','method','frames','all','hole','body','vacated','dt','added'])
        for key,a in records.items():
            if 'num' not in a:continue
            for m,d in summarize([a])['methods'].items():writer.writerow([key,m,a['frames']]+[d[k] for k in ('all','hole','body','vacated','dt','added')])
    tracking()
    print('complete')
