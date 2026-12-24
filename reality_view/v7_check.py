"""Audit held-out labels, splits, results, checkpoints, visualizations and cached replay."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import cv2
from safetensors import safe_open
from v7_common import *
from v7_evaluate import cases,regions,loadx,loady,score,summarize,METHODS
from v7_train import STEPS
from v7_project import encode,historical,warp

cv2.setNumThreads(1)


def audit(real,sim,meta):
    logs=defaultdict(set)
    seeds=defaultdict(set)
    for rig in meta.values():
        logs[rig['log']].add(rig['split'])
        for cam in rig['cams']:
            assert np.all(np.diff(cam['ts'])>0)
    for r in sim:seeds[r['seed']].add(r['split'])
    assert all(len(v)==1 for v in [*logs.values(),*seeds.values()])
    assert len({r['id'] for r in real+sim})==len(real+sim)
    def check_rig(m):
        rig=Rig(m)
        for c in range(len(rig.cams)):rig.get(c,0)
        for r in real:
            if r['scene']!=rig.name:continue
            assert r['split']==rig.split
            c,i=r['cam'],r['i']
            t=rig.ts[c][i]
            src=r['sources']
            assert list(map(tuple,src[1:]))==rig.sources(c,i)
            assert src[0][0]==c and src[0][1]<i
            assert all(rig.cams[a]['files'][j]!=rig.cams[c]['files'][i] for a,j in src)
            gaps=[int(t-rig.ts[a][j]) for a,j in src]
            assert gaps==r['gaps'] and 490000000<=gaps[0]<=620000000
            assert all(0<=g<=110000000 for g in gaps[1:])
            y=loady([r])[0]
            assert np.array_equal(y,rig.get(c,i)[0]) and sha256(y.tobytes()).hexdigest()==r['target_hash']
            # Rebuild the inputs from the three listed sources without the target frame.
            geom=rig.k[c],rig.poses[c][i]
            base=historical(rig.get(*src[0]),*geom)
            aux=[warp(rig.get(*s),*geom) for s in src[1:]]
            assert np.array_equal(loadx([r])[0],encode(base,aux,gaps))
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(check_rig,meta.values()))
    return dict(streams=sum(len(m['cams']) for m in meta.values()),
                frames=sum(len(c['ts']) for m in meta.values() for c in m['cams']),
                logs=dict(Counter(next(iter(v)) for v in logs.values())),
                splits={k:dict(Counter(r['split'] for r in rows)) for k,rows in [('real',real),('sim',sim)]},
                rebuilt=len(real),seeds=len(seeds))


def training(rows):
    pools={r['id']:r['domain'] for r in rows if r['split']=='train'}
    result={}
    for name in ('sim','real','joint'):
        f=ROOT/'weights'/name
        records=[json.loads(line) for line in f.with_suffix('.jsonl').read_text().splitlines()]
        assert [r['step'] for r in records]==list(range(1,STEPS+1))
        expected={'real':2,'sim':2} if name=='joint' else {name:4}
        for r in records:
            assert Counter(pools[key] for key in r['ids'])==expected
            assert np.isfinite([r['loss'],r['active_mae']]).all()
        best=min((r for r in records if 'val' in r),key=lambda r:r['val']['score'])
        path=f.with_suffix('.safetensors')
        with safe_open(path,framework='np') as checkpoint:
            tensors=[checkpoint.get_tensor(k) for k in checkpoint.keys()]
            assert all(np.isfinite(t).all() for t in tensors)
            info=checkpoint.metadata()
            assert info['stage']==name and int(info['step'])==best['step'] and float(info['score'])==best['val']['score']
        result[name]=dict(params=sum(t.size for t in tensors),step=best['step'],val=best['val'],steps=STEPS,
                          sha256=sha256(path.read_bytes()).hexdigest())
    return result


def graded(item):
    key,rows=item
    rec=metrics['rows'][key]
    x,y=loadx(rows),loady(rows)
    masks=regions(rows,x)
    locked=~masks['new' if rows[0]['domain']=='sim' else 'aux']
    counts={k:int(v.sum()) for k,v in masks.items()}
    if 'body' in masks:
        h=masks['hole']
        counts['dt']=int((h[1:]|h[:-1]).sum())
    assert rec['denom']==counts
    with np.load(ROOT/'eval'/(key+'.npz')) as a:
        base=a['base']
        assert np.array_equal(x[...,:3],base)
        if 'body' in masks:
            with np.load(V6/'eval'/(key+'.npz')) as old:
                assert np.array_equal(base,old['v6']) and np.array_equal(old['valid'],~masks['hole'])
        for k in METHODS:
            img=a[k]
            assert np.array_equal(img[locked],base[locked]),(key,k)
            assert rec['num'][k]==score(img,y,masks),(key,k)
            if k=='joint':assert rec['sha256']==sha256(img.tobytes()).hexdigest()
    return len(rows)


def replay(r):
    with np.load(ROOT/'eval'/('high_'+r['name']+'.npz')) as a:
        m,h,b,y=a['mask'],a['holes'],a['base'],a['joint']
        assert not (m&~h).any() and r['unknown']==h.sum() and r['eligible']==m.sum()
        assert np.array_equal(b[~m],y[~m]) and len(y)==r['n']
        if r['name']=='av2':
            bench=load('benchmark')
            assert len(bench['digests'])==bench['frames']+bench['warmup']==91
            assert [sha256(im.tobytes()).hexdigest() for im in y[:91]]==bench['digests']
        return len(y)


def check_media(r):
    path=ROOT/'media'/r['key']
    for k in r['fields']:
        img=cv2.imread(str(path)+'.'+k+'.jpg')
        cols=r['cols']
        assert img.shape==(((len(r['ids'])+cols-1)//cols)*H,cols*W,3)
    for k,shape in [('joint',(H,W)),('compare',(2*(H+26),3*W))]:
        cap=cv2.VideoCapture(str(path)+'.'+k+'.mp4',cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        assert cap.isOpened()
        total=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==shape
            total+=1
        cap.release()
        assert total==r['n'],path
    return len(r['fields'])


if __name__=='__main__':
    real,sim=load('real'),load('sim')
    data=audit(real,sim,{r['name']:r for r in load('rigs')})
    data['training']=training(real+sim)
    print('splits and training',data)
    metrics=load('metrics')
    inputs=cases()
    assert set(metrics['rows'])==set(inputs)
    for k,obj in metrics['groups'].items():
        assert obj==summarize([v for v in metrics['rows'].values() if v['partition']==k])
    with ThreadPoolExecutor(max_workers=3) as pool:
        data['graded']=sum(pool.map(graded,inputs.items()))
        data['high']=sum(pool.map(replay,load('high')))
        print('checked all arrays',data['graded'],data['high'])
        media=load('media')
        assert {r['key'] for r in media}==set(inputs)|{'high_'+r['name'] for r in load('high')}
        data['sheets']=sum(pool.map(check_media,media))
    data['mp4']=2*len(media)
    data['replay_matches']=len(load('benchmark')['digests'])
    save('checks',data)
    print('complete',data['mp4'],data['sheets'])
