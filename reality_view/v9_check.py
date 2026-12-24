"""Audit split membership, decoded outputs and metrics without running inference."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import cv2
from safetensors import safe_open
from v9_common import *
from v9_evaluate import source, masks, measure, summarize
from v9_detection import summary
cv2.setNumThreads(1)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def training():
    train={r['id'] for r in jobs('train')}
    labels=load('labels')
    real={r['key'] for r in labels['rows'] if r['split']=='train'}
    assert all(r['split']==split(r['n']) for r in labels['rows'])
    assert len(real)==labels['summary']['train']['images']
    det=load('detection')
    for group,value in det['groups'].items():
        filtered=[r for r in det['rows'] if r['split']==group]
        assert {r['key'] for r in filtered}=={r['key'] for r in labels['rows'] if r['split']==group}
        assert value==summary(filtered)
    result={}
    for k,n,field in [('boxes',1536,'validation'),('motion',1440,'val')]:
        path=WEIGHTS/(k+'.safetensors')
        with safe_open(path,framework='np') as f:
            meta=f.metadata()
            params=[f.get_tensor(a) for a in f.keys()]
            assert all(np.isfinite(v).all() for v in params)
        trace=[json.loads(s) for s in (WEIGHTS/(k+'.jsonl')).read_text().splitlines()]
        assert [s['step'] for s in trace]==list(range(1,n+1))
        for s in trace:
            assert np.isfinite(s['loss'])
            if k=='boxes':
                a,b=s['keys']
                assert len(a)==len(b)==3 and set(a)<=real
                assert all(name.rsplit('_',1)[0] in train for name in b)
            else:
                assert s['scene'] in train and 0<=s['first']<=4
        best=min((s for s in trace if field in s),key=lambda s:s[field]['score'])['step']
        assert int(meta['step'])==best
        result[k]=dict(steps=n,best=best,params=sum(v.size for v in params),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def verify(item):
    key=item['key']
    r=records[key]
    base=source(key)
    h=base[...,6]>0
    side=base[...,7]>0
    assert len(h)==r['frames']==item['n']==len(load('data/'+key))
    assert h.sum()==r['holes'] and not (side&~h).any()
    real=r['split']=='real'
    if not real:
        with np.load(V8/'data'/(key+'.truth.npz')) as a:
            gt,body=a['target'],a['body']
    with np.load(ROOT/'data'/(key+'.npz')) as a, np.load(ROOT/'eval'/(key+'.npz')) as pred:
        for k in ['full','static','unfiltered']:
            m,y=a[k],pred[k]
            accepted=m[...,3]>0
            assert not accepted[:2].any() and not (accepted&~h).any()
            assert set(np.unique(m[...,3]))<={0,102,153,204,255}
            assert not ((m[...,6]>0)&~accepted).any()
            locked=~(side|accepted)
            assert np.array_equal(y[locked],base[...,:3][locked])
            if k=='full':
                assert digest(y)==r['sha256'] and (side|accepted).sum()==r['v9cover']
                assert (m[...,6]>0).sum()==r['dynamic']
                if not real:
                    regions=masks(base,body,m)
                    den={q:int(x.sum()) for q,x in regions.items()}
                    den['dt']=int((h[1:]|h[:-1]).sum())
                    assert r['den']==den
            if not real:assert r['num'][k]==measure(y,gt,regions)
    with np.load(V8/'eval'/(key+'.npz')) as a:
        oldmask=a['count']>0 if real else np.load(V8/'data'/(key+'.x.npy'),mmap_mode='r')[...,11]>0
        assert (side|oldmask).sum()==r['v8cover']
        if not real:
            assert r['num']['v7']==measure(base[...,3:6],gt,regions)
            assert r['num']['v8']==measure(a['v8'],gt,regions)
    return len(h)


def movie(path,shape,n):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    i=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape[:2]==shape
        i+=1
    cap.release()
    assert n==i, (path,n,i)


def media(item):
    key=str(ROOT/'media'/item['key'])
    cols=item['cols']
    height=(len(item['ids'])+cols-1)//cols
    for name in item['fields']:
        assert cv2.imread(key+'.'+name+'.jpg').shape[:2]==(height*H,cols*W)
    movie(key+'.v9.mp4',(H,W),item['n'])
    movie(key+'.compare.mp4',(2*(H+26),3*W),item['n'])
    return len(item['fields'])


if __name__=='__main__':
    schedule=load8('schedule')
    assert len({r['seed'] for r in schedule})==len({r['id'] for r in schedule})==len(schedule)
    info=dict(weights=training(),splits=dict(Counter(r['split'] for r in schedule)))
    print(info)
    stats=load('metrics')
    records=stats['rows']
    items=load('media')
    assert len(items)==len(records)==len({r['key'] for r in items})
    assert set(records)=={r['id'] for r in jobs('test','confirm','long')}|{'high_'+r['name'] for r in load8('high')}
    for k,v in stats['groups'].items():assert v==summarize([a for a in records.values() if a['split']==k])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for k in ('sim','high'):
            info[k]=sum(pool.map(verify,[r for r in items if (r['group']=='real')==(k=='high')]))
            print('verified',k,info[k])
        info['sheets']=sum(pool.map(media,items))
        info['videos']=2*len(items)+1
    for p in load('panels'):
        assert cv2.imread(str(ROOT/'media'/(p['key']+'.jpg'))).shape[:2]==(H,2*W)
    sustained=load('sustained')
    with np.load(ROOT/'eval/overlap.npz') as a:
        assert digest(a['rgb'])==sustained['sha256']==load('overlap')['sha256']
    movie(ROOT/'media/high_av2.fast.mp4',(H,W),sustained['n'])
    save('checks',info)
    print('complete',info)
