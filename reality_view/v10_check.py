"""Recompute metrics from raw saved pixels. Audit splits, checkpoints and media."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from safetensors import safe_open
import hashlib
import cv2
from v10_common import *
from v10_detection import aggregate,shared
from v10_evaluate import references,source,score,summarize
from v9_check import digest,movie
from v9_identity import compare
cv2.setNumThreads(1)


def training():
    meta=load('rigs')
    assert len(set([AV.name]+[m['log'] for m in meta]))==len(meta)+1==12
    assert Counter(m['split'] for m in meta)==dict(train=5,dev=1,test=2,extra=3)
    assert all(len(c['ts'])==84 for m in meta for c in m['cams'])
    split={m['name']:m['split'] for m in meta}
    labels=load('labels')['rows']
    assert len({r['key'] for r in labels})==len(labels)
    assert all(r['rig']=='av2' or split[r['rig']]==r['group'] for r in labels)
    allowed={r['key'] for r in labels if r['group'] in ('train','legacy_train')}
    train={r['id'] for r in jobs('train')}
    assert not train&{r['id'] for r in jobs('val','test','confirm','long')}
    result={}
    for k,n in [('instances',2160),('legacy',2160),('motion',1440)]:
        trace=[json.loads(s) for s in (WEIGHTS/(k+'.jsonl')).read_text().splitlines()]
        assert [s['step'] for s in trace]==list(range(1,n+1))
        for s in trace:
            assert np.isfinite(s['loss'])
            if k=='motion':assert s['scene'] in train and 0<=s['first']<=2
            else:
                a=s['keys']
                assert len(a)==8 and set(a[:6])<=allowed
                assert sum(not key.startswith('av_') for key in a[:6])==(3 if k=='instances' else 0)
                assert all(key.rsplit('_',1)[0] in train for key in a[6:])
        best=min([s for s in trace if 'val'in s],key=lambda s:s['val']['score'])
        path=WEIGHTS/(k+'.safetensors')
        with safe_open(path,framework='np') as f:
            assert int(f.metadata()['step'])==best['step']
            params=[f.get_tensor(t) for t in f.keys()]
            assert all(np.isfinite(v).all() for v in params)
        result[k]=dict(steps=n,best=best['step'],params=sum(v.size for v in params),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    options=load('settings')
    assert max(options['grid'],key=lambda a:a['value'])['settings']==options['chosen']
    return result


def detection():
    det=load('detection')
    for g,d in det['groups'].items():
        rows={k:[r for r in records if r['group']==g or (g=='new' and r['group'] in ('test','extra'))] for k,records in det['rows'].items()}
        assert shared(rows)==d['common']
        for k,v in rows.items():assert aggregate(v)==d['methods'][k]
    identity=load('identity')
    for name,info in identity.items():
        if name=='new':continue
        rows=sorted([r for r in load('labels')['rows'] if r['rig']==name and r['c']==0 and r['group'] in ('test','extra','legacy_test')],key=lambda r:r['n'])
        old=V9/'data/high_av2.npz' if name=='av2' else ROOT/'eval'/f'high_{name}.old.npz'
        for k,path in [('v9',old),('full',ROOT/'data'/f'high_{name}.npz')]:
            with np.load(path) as a:ids=a['ids']
            assert compare([(targets(r)[0],ids[r['i']]) for r in rows])==info[k]


def verify(item):
    key=item['key']
    r=records[key]
    base=source(key)
    h=base[...,6]>0
    assert len(h)==r['frames']==item['n']==len(load('data/'+key)['tracks'])
    y8,m8,m9=references(key)
    with np.load(ROOT/'data'/(key+'.npz')) as a:mem={k:a[k] for k in ('full','static','short')}
    with np.load(ROOT/'eval'/(key+'.npz')) as a:y=dict(a)
    assert np.array_equal(y8,y['v8'])
    if not key.startswith('high_log'):
        with np.load(V9/'eval'/(key+'.npz')) as a:assert np.array_equal(y['v9'],a['full'])
    for k,m in mem.items():
        ok=m[...,3]>0
        assert not ok[:2].any() and not (ok&~h).any()
        assert not ((m[...,6]>0)&~ok).any() and set(np.unique(m[...,3]))<={0,102,153,204,255}
        locked=(base[...,7]==0)&~ok
        assert np.array_equal(base[...,:3][locked],y[k][locked])
    assert dict(split=item['group'],**score(key,base,mem,y,m8,m9[...,3]>0))==r
    return len(h)


def media(item):
    key=str(ROOT/'media'/item['key'])
    cols=item['cols']
    height=(len(item['ids'])+cols-1)//cols
    for k in item['fields']:assert cv2.imread(key+'.'+k+'.jpg').shape[:2]==(height*H,cols*W)
    movie(key+'.v10.mp4',(H,W),item['n'])
    movie(key+'.compare.mp4',(2*(H+26),3*W),item['n'])
    return len(item['fields'])


if __name__=='__main__':
    info=dict(weights=training())
    print(info)
    detection()
    stats=load('metrics')
    records=stats['rows']
    items=load('media')
    assert len(items)==len(records)==len({r['key'] for r in items})==98
    for k,v in stats['groups'].items():assert v==summarize([r for r in records.values() if r['split']==k])
    with ThreadPoolExecutor(max_workers=3) as pool:
        info['frames']=sum(pool.map(verify,items))
        print('verified',info['frames'])
        info['sheets']=sum(pool.map(media,items))
        info['videos']=2*len(items)+1
    for p in load('panels'):assert cv2.imread(str(ROOT/'media'/(p['key']+'.jpg'))).shape[:2]==(H,3*W)
    with np.load(ROOT/'eval/stream.npz') as a:assert digest(a['rgb'])==load('sustained')['sha256']
    movie(ROOT/'media/high_av2.fast.mp4',(H,W),load('sustained')['n'])
    save('checks',info)
    print('complete',info)
