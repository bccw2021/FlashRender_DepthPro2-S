"""Verify frozen train/val/test partitions, outputs and media, on CPU."""
import json
import cv2
import numpy as np
from safetensors import safe_open
from v3_check import verify_video
from v3_train import samples
from v4_metrics import ROOT,summarize,cases,METHODS


def main():
    v,t,_=samples()
    names={r['id'] for r in t}
    extra=json.loads((ROOT/'independent.json').read_text())['rows']
    metrics=json.loads((ROOT/'metrics.json').read_text())
    media=json.loads((ROOT/'media.json').read_text())
    assert len(extra)==32 and len(media)==39 and len({x['source_hash'] for x in extra})==32
    assert not {r['source_sha256'] for r in t+v}&{x['source_hash'] for x in extra}
    assert summarize(metrics['rows'])==metrics['groups']
    result=dict(steps={},valid=0,frames=0,stream={},prefix={},videos=0,void=0)
    for stage,n in [('motion',2512),('detail',1256),('refine',512)]:
        rows=[json.loads(s) for s in (ROOT/'weights'/(stage+'.jsonl')).read_text().splitlines()]
        assert len(rows)==n and all(np.isfinite(r['loss']) and r['id'] in names for r in rows)
        best=min((r for r in rows if 'validation' in r),key=lambda item:item['validation']['score'])
        with safe_open(ROOT/'weights'/(stage+'.safetensors'),framework='np') as f:
            assert int(f.metadata()['step'])==best['step']
            assert all(np.isfinite(f.get_tensor(k)).all() for k in f.keys())
            params=sum(f.get_tensor(k).size for k in f.keys())
        result['steps'][stage]=dict(n=n,best=best['step'],parameters=params)
    for r in t+v+[r for r in cases() if r['frames']==9]:
        with np.load(ROOT/'labels'/(r['id']+'.npz')) as a:
            assert a['hash'].item()==r['source_sha256'] and a['target_hash'].item()==r['target_sha256']
            result['void']+=sum(int((a[k]==255).sum()) for k in ['source','target'])
    for r in cases():
        name=r['id']
        assert name not in names
        n=r['frames']
        with np.load(ROOT/'eval'/(name+'.npz')) as a:
            mask=a['valid']
            assert len(mask)==n and not np.any(a['age'][mask])
            assert not np.any(a['age']>np.arange(n)[:,None,None])
            anchor=a['warp'][mask]
            for method in METHODS:
                if method in a:assert np.array_equal(a[method][mask],anchor)
            result['valid']+=int(mask.sum())
            result['frames']+=n
            if 'prefix' in a:result['prefix'][name]=int(a['prefix'])
            if name in ('city','city832'):
                stream=np.load(ROOT/(name+'_stream.npy'))
                diff=np.abs(stream.astype('int16')-a['v4'])
                assert diff[mask].max()==0 and diff.mean()<.02
                result['stream'][name]=dict(mae=float(diff.mean()),maximum=int(diff.max()),known_max=0)
        c,rows,w,h=media[name]['layout']
        for k in media[name]['channels']:
            assert cv2.imread(str(ROOT/'media'/f'{name}.{k}.webp')).shape==(rows*h,c*w,3)
        for variant in ('v4','compare'):
            verify_video(ROOT/'media'/f'{name}.{variant}.mp4',n)
            result['videos']+=1
    assert len(result['prefix'])==5
    verify_video(ROOT/'demo.mp4',81)
    (ROOT/'checks.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':main()
