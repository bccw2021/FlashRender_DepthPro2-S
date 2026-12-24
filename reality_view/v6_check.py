"""CPU verification of train/test disjointness, media, provenance and every prediction."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from safetensors import safe_open
from v3_check import verify_video
from v6_common import ROOT,OUT,dataset,realset,manifest,read
from v6_evaluate import cases,signature,PREFIX,METHODS
from v6_metrics import summary


def check_hash(r):
    d=read(r)
    for key,field in [('src','source_sha256'),('target','target_sha256')]:
        if key in d:assert hashlib.sha256(d[key].numpy().tobytes()).hexdigest()==r[field],r['id']


def main():
    result=dict(steps={},videos=0,frames=0,valid=0,stream={},prefix={},sprites=0,clips=len(cases()))
    train=dataset('train')
    sim=manifest('data')+manifest('confirm')
    real=[r for s in ('train','val','test','confirm') for r in realset(s)]
    assert len(real)==len({r['group'] for r in real})==len({r['source_sha256'] for r in real})==120
    assert Counter(r['split'] for r in real)==dict(train=80,val=4,test=24,confirm=12)
    assert len(sim)==3192==len({r['seed'] for r in sim})==len({r['source_sha256'] for r in sim})
    assert sorted(Counter(r['group'] for r in train).values())==[512]*6
    assert not {r['source_sha256'] for r in cases()}&{r['source_sha256'] for r in train+dataset('val')+real}
    assert len({r['id'] for r in cases()})==151
    assert len({r['target_sha256'] for r in sim})==3192
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check_hash,sim+real))
    for stage in ('front','layer'):
        hist=[json.loads(s) for s in (OUT/(stage+'.jsonl')).read_text().splitlines()]
        assert len(hist)==len(train)==3072
        assert {t['id'] for t in hist}=={r['id'] for r in train}
        assert all(r['step']==i and np.isfinite(r['loss']) for i,r in enumerate(hist,1))
        if stage=='front':assert {t['road'] for t in hist}=={r['id'] for r in realset('train')}
        best=min((r for r in hist if 'validation' in r),key=lambda r:r['validation']['score'])
        with safe_open(OUT/(stage+'.safetensors'),framework='np') as f:
            assert best['step']==int(f.metadata()['step'])
            assert best['validation']['score']==float(f.metadata()['score'])
            assert all(np.isfinite(f.get_tensor(k)).all() for k in f.keys())
            result['steps'][stage]=dict(n=len(hist),best=best['step'],params=sum(f.get_tensor(k).size for k in f.keys()))
    print('hashes, splits and weights passed',result['steps'])
    media=manifest('media')
    metrics=manifest('metrics')
    assert set(media)==set(metrics['rows'])=={r['id'] for r in cases()}
    assert metrics['groups']==summary(metrics['rows'])
    for r in manifest('audit')['rows']:
        assert cv2.imread(str(ROOT/'media'/(r['name']+'.png'))).shape==(256,1248,3)
    sig=signature()
    for i,r in enumerate(cases()):
        name=r['id']
        n=r['frames']
        with np.load(ROOT/'eval'/(name+'.npz')) as a:
            assert a['signature'].item()==sig
            valid=a['valid']
            assert not a['age'][valid].any()
            assert (a['age']<=np.arange(n)[:,None,None]).all()
            assert len(valid)==n and not a['cloud'][0].any()
            anchor=a['v5'][valid]
            for k in METHODS[1:]:
                assert np.array_equal(a[k][valid],anchor),(name,k)
            assert np.isfinite(a['tracks']).all()
            if 'prefix' in a:result['prefix'][name]=int(a['prefix'])
            result['frames']+=n
            result['valid']+=int(valid.sum())
            if name in ('city','city832'):
                pred=np.load(ROOT/(name+'_stream.npy'))
                assert np.array_equal(pred,a['v6']),name
                result['stream'][name]=0
            rows=manifest('media/'+name+'.tracks')['frames']
            assert len(rows)==n
            for records,tracks in zip(rows,a['tracks']):
                assert records==tracks[tracks[:,0]>0].tolist()
        cols,rows,w,h=media[name]['layout']
        for k in media[name]['channels']:
            im=cv2.imread(str(ROOT/'media'/f'{name}.{k}.webp'))
            assert im.shape==(rows*h,cols*w,3),(name,k)
            result['sprites']+=1
        for k in (['v6','compare','tracks'] if n>9 else ['v6','compare']):
            verify_video(ROOT/'media'/f'{name}.{k}.mp4',n)
            result['videos']+=1
        if i%20==0:print('checked',i+1)
    assert set(result['prefix'])==set(PREFIX)
    verify_video(ROOT/'demo.mp4',81)
    result['videos']+=1
    result['signature']=sig
    (ROOT/'checks.json').write_text(json.dumps(result,indent=2))
    print('complete',result)


if __name__=='__main__':main()
