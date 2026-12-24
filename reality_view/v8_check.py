"""Post-run audit using the saved RGB arrays, original split manifests and decoded media."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import cv2
from safetensors import safe_open
from v8_common import *
from v8_net import inject
from v8_evaluate import masks,score,summarize,METHODS
cv2.setNumThreads(1)


def training():
    trained=set(r['id'] for r in jobs if r['split']=='train')
    result={}
    best_schedule=None
    for k in ['align','photo','temporal']:
        path=WEIGHTS/(k+'.safetensors')
        with safe_open(path,framework='np') as f:
            meta=f.metadata()
            params=[f.get_tensor(a) for a in f.keys()]
            assert all(np.isfinite(v).all() for v in params)
        if k=='align':
            best=load('depth')['step']
            steps=load('depth')['steps']
            assert sum(a.size for a in params)==load('depth')['params']
        else:
            trace=[json.loads(s) for s in (WEIGHTS/(k+'.jsonl')).read_text().splitlines()]
            steps=len(trace)
            assert [s['step'] for s in trace]==list(range(1,1153))
            assert all(s['scene'] in trained and 0<=s['start']<=4 and np.isfinite(s['loss']) for s in trace)
            schedule=[(s['scene'],s['start']) for s in trace]
            if best_schedule:assert schedule==best_schedule
            best_schedule=schedule
            best=min((s for s in trace if 'val' in s),key=lambda s:s['val']['score'])['step']
        assert int(meta['step'])==best
        result[k]=dict(steps=steps,best=best,params=sum(v.size for v in params),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def sparse():
    rows=load('lidar')
    assert len({(r['c'],r['i']) for r in rows})==len(rows)==157*7
    assert all(r['split']==split(r['n']) for r in rows)
    for n in range(157):
        with np.load(ROOT/'lidar'/f'{n:03d}.npz') as a:
            for c in range(7):
                ix,z=a[f'ix{c}'],a[f'z{c}']
                assert len(ix)==len(z)==rows[n*7+c]['pixels']
                assert np.all(np.diff(ix)>0) and z.min()>=1.5 and z.max()<=80
    times=[np.array([r['image'] for r in rows if r['split']==k]) for k in ('train','val','test')]
    gaps=[(b.min()-a.max())/1e9 for a,b in zip(times,times[1:])]
    assert min(gaps)>1
    return gaps


def evaluate(key):
    r=records[key]
    x=np.load(ROOT/'data'/(key+'.x.npy'))
    with np.load(ROOT/'data'/(key+'.truth.npz')) as a:
        target=a['target']
        regions=masks(x,a['body'])
    h=regions['hole']
    assert not regions['memory'][:2].any()
    den={k:int(m.sum()) for k,m in regions.items()}
    den['dt']=int((h[1:]|h[:-1]).sum())
    assert den==r['den']
    with np.load(ROOT/'eval'/(key+'.npz')) as a:
        pred=a['v8']
        assert np.array_equal(inject(a['learned'],x[...,8:11],regions['new']),pred)
        assert np.array_equal(pred[~regions['union']],x[...,:3][~regions['union']])
        assert hashlib.sha256(pred.tobytes()).hexdigest()==r['sha256']
        if not key.startswith('long_'):
            with np.load(V7/'eval'/(key+'.npz')) as oldfile:
                assert np.array_equal(a['v7'],oldfile['joint']) and np.array_equal(a['v6'],oldfile['base'])
        for name in METHODS:assert score(a[name],target,regions)==r['sums'][name]
    return len(x)


def high(r):
    key='high_'+r['name']+'.npz'
    with np.load(V7/'eval'/key) as a:
        base,h,s=a['base'],a['holes'],a['mask']
    with np.load(ROOT/'eval'/key) as a:
        y=a['v8']
        count=a['count']
        assert set(np.unique(count)).issubset({0,2,3,4,5})
        m=count>0
        assert not m[:2].any() and not (m&~h).any()
        assert np.array_equal(y,inject(a['learned'],a['memory'],m&~s))
        assert np.array_equal(base[~(s|m)],y[~(s|m)])
        assert int((m&~s).sum())==r['new'] and s.sum()==r['v7'] and h.sum()==r['holes']
        if r['name']=='av2':
            digests=load('benchmark')['digests']
            assert len(digests)==91 and [hashlib.sha256(im.tobytes()).hexdigest() for im in y[:91]]==digests
        return len(y)


def media(item):
    key=str(ROOT/'media'/item['key'])
    cols=item['cols']
    height=(len(item['ids'])+cols-1)//cols
    for name in item['fields']:
        assert cv2.imread(key+'.'+name+'.jpg').shape[:2]==(height*H,cols*W)
    for name,shape in [('v8',(H,W)),('compare',(2*(H+26),3*W))]:
        cap=cv2.VideoCapture(key+'.'+name+'.mp4',cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        n=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==shape
            n+=1
        cap.release()
        assert n==item['n']
    return len(item['fields'])


if __name__=='__main__':
    jobs=load('schedule')
    assert len({r['seed'] for r in jobs})==len(jobs)
    info=dict(weights=training(),gaps=sparse(),splits=dict(Counter(r['split'] for r in jobs)))
    print(info)
    stats=load('metrics')
    records=stats['rows']
    for k,v in stats['groups'].items():assert v==summarize([a for a in records.values() if a['split']==k])
    with ThreadPoolExecutor(max_workers=3) as pool:
        info['sim']=sum(pool.map(evaluate,records))
        info['high']=sum(pool.map(high,load('high')))
        print('verified arrays',info['sim'],info['high'])
        items=load('media')
        assert {r['key'] for r in items}==set(records)|{'high_'+s['name'] for s in load('high')}
        info['sheets']=sum(pool.map(media,items))
        info['videos']=2*len(items)
    for p in load('panels'):
        assert cv2.imread(str(ROOT/'media'/(p['key']+'.jpg'))).shape[:2]==(2*H,2*W)
    save('checks',info)
    print('complete',info)
