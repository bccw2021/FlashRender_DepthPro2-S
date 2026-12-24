"""Offline checks on caches, splits, checkpoints, inference outputs and delivered videos."""
import json
import hashlib
from pathlib import Path
import numpy as np
import cv2
import torch
from safetensors import safe_open
from v3_model import ROOT,V2,Student
from v3_train import OUT,samples,load
from v3_evaluate import cases,METHODS
from v3_metrics import aggregate

cv2.setNumThreads(1)


def verify_video(path,n):
    cap=cv2.VideoCapture(str(path))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-20)<.001
    count=0
    while True:
        ok,img=cap.read()
        if not ok:break
        assert img is not None
        count+=1
    cap.release()
    assert count==n,(path,count,n)


def check():
    val,warm,paired=samples()
    assert len(set(r['id'] for r in paired))==96
    assert not set(r['group'] for r in warm)&set(r['group'] for r in cases())
    assert not set(r['group'] for r in val)&set(r['group'] for r in cases())
    weights=hashlib.sha256((V2.parent/'mid/mid_v1/geometry_adapter.safetensors').read_bytes()).hexdigest()
    for r in paired[:96]:
        if r['id'].startswith('cross'):
            p=load(ROOT/'priors'/(r['id']+'.pt'))
            assert p['digest'][0]==weights and p['meta']==r
        else:
            p=load(V2/'priors'/(r['id']+'_9.pt'))
            assert p['meta']['weights']==weights and p['meta']['nfe']==4
            assert p['meta']['source']==r['source_sha256'] and p['meta']['split']=='train'
    checks=dict(steps={},video_count=0,valid_pixels=0,stream={},prefix={},parameters=sum(p.numel() for p in Student().parameters()))
    for stage,queue in [('warm',warm),('control',paired),('distill',paired)]:
        rows=[json.loads(s) for s in (OUT/(stage+'.jsonl')).read_text().splitlines()]
        assert [r['id'] for r in rows]==[r['id'] for r in queue]
        assert all((r['teacher']>0)==(stage=='distill') for r in rows)
        assert all(np.isfinite(r['loss']) and np.isfinite(r['grad']) for r in rows)
        with safe_open(OUT/(stage+'.safetensors'),framework='pt') as f:
            meta=f.metadata()
            assert all(torch.isfinite(f.get_tensor(key)).all() for key in f.keys())
        best=min((r for r in rows if 'val' in r),key=lambda x:x['val']['score'])
        assert best['step']==int(meta['step'])
        checks['steps'][stage]=[len(queue),best['step']]
    media=json.loads((ROOT/'media.json').read_text())
    metrics=json.loads((ROOT/'metrics.json').read_text())
    assert aggregate(metrics['rows'])==metrics['groups']
    assert len(media)==len(metrics['rows'])==39
    for r in cases():
        name=r['id']
        layout=media[name]
        c,rows,w,h=layout['layout']
        for key in layout['channels']:
            im=cv2.imread(str(ROOT/'media'/f'{name}.{key}.webp'))
            assert im.shape==(rows*h,c*w,3)
        for key in ('v3','compare'):
            verify_video(ROOT/'media'/f'{name}.{key}.mp4',r['frames'])
            checks['video_count']+=1
        with np.load(ROOT/'eval'/(name+'.npz')) as a:
            valid=a['valid']
            assert valid.shape[0]==r['frames'] and not np.any(a['history']&valid)
            assert metrics['rows'][name]['hole_count']==int((~valid).sum())
            checks['valid_pixels']+=int(valid.sum())
            ref=a['warp'][valid]
            for key in METHODS:
                if r['frames']==9:assert key in a
                if key in a:assert np.array_equal(a[key][valid],ref)
            if 'causal_prefix' in a:checks['prefix'][name]=int(a['causal_prefix'])
            if name in ('city','city832'):
                stream=np.load(ROOT/(name+'_stream.npy'))
                err=np.abs(a['distill'].astype('int16')-stream)
                assert err[valid].max()==0 and err.mean()<.01
                checks['stream'][name]=dict(mean=float(err.mean()),maximum=int(err.max()),known_max=0)
    assert len(checks['prefix'])==4
    verify_video(ROOT/'demo.mp4',81)
    (ROOT/'checks.json').write_text(json.dumps(checks,indent=2))
    print(checks)


if __name__=='__main__':check()

