"""Offline integrity checks, independent from training and web display."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
from safetensors.torch import load_file
import torch
from v2_data import MID,ROOT,DELTA,read
from v2_model import HoleDecoder
from v2_infer import cases

cv2.setNumThreads(1)
torch.set_num_threads(2)


def video(path,n,h,w,fps):
    cap=cv2.VideoCapture(str(path))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<1e-2, path
    for _ in range(n):
        ok,frame=cap.read()
        assert ok and frame.shape==(h,w,3),path
    assert not cap.read()[0]
    cap.release()


def split():
    old=json.loads((MID/'pairs.json').read_text())
    rows=json.loads((ROOT/'pairs.json').read_text())
    assert len({r['seed'] for r in rows})==len(rows)==1032
    assert len({r['source_sha256'] for r in rows+old})==len(rows+old)
    assert len({r['target_sha256'] for r in rows+old})==len(rows+old)
    assert Counter(r['split'] for r in rows)=={'train':1000,'val':16,'test':16}
    clips=json.loads((ROOT/'clips/manifest.json').read_text())
    train_ids={r['group'] for r in rows+old if r['split']=='train'}
    assert all(q['group'] not in train_ids for q in clips)
    assert next(x for x in clips if x['id']=='fresh')['group'] not in {x['group'] for x in old}
    assert all(x.get('seed') not in {r['seed'] for r in rows} for x in clips)
    for r in rows:
        d=read(r)
        assert d['taps'].shape==(4,9,16,26,384)
        assert np.allclose(d['src_pose'].numpy() @ DELTA,d['tgt_pose'].numpy())
        assert hashlib.sha256(d['src'].numpy().tobytes()).hexdigest()==r['source_sha256']
        assert hashlib.sha256(d['target'].numpy().tobytes()).hexdigest()==r['target_sha256']
    print('PASS 1032 pairs, original and held-out split, source/target hashes, poses',flush=True)
    return {r['id']:r for r in rows+old}


def checkpoint(root,rows):
    for stage,n in [('warm',1064),('render',320)]:
        history=[json.loads(s) for s in (root/f'{stage}.jsonl').read_text().splitlines()]
        train=[s for s in history if s['event']=='train']
        val=[s for s in history if s['event']=='val']
        assert len(val)==5
        assert [s['step'] for s in train]==list(range(1,n+1))
        assert all(math.isfinite(s['loss']) for s in history)
        assert all(rows[s['id']]['split']=='train' for s in train)
        assert all(math.isfinite(s['grad']) and s['grad']>=0 for s in train)
        counts=Counter(s['id'] for s in train)
        assert len(counts)==(1032 if stage=='warm' else 80)
        assert all(k==(4 if stage=='render' else (1 if rows[name]['domain']=='sim' else 2)) for name,k in counts.items())
        best=torch.load(root/f'{stage}_best.pt',map_location='cpu',weights_only=True)
        assert best['step']==min(val,key=lambda q:q['loss'])['step']
        assert best['digest']==hashlib.sha256((ROOT/'pairs.json').read_bytes()).hexdigest()
        weights=load_file(root/f'{stage}.safetensors')
        net=HoleDecoder()
        net.load_state_dict(weights,strict=True)
        assert all(torch.equal(weights[k],v) for k,v in best['net'].items())
        print('PASS',stage,n,'best step',best['step'],sum(x.numel() for x in net.parameters()),flush=True)


def results(root):
    report=json.loads((root/'metrics.json').read_text())
    assert len(report['cases'])==31
    media=root/'media'
    digests=[hashlib.sha256((root/f'{s}.safetensors').read_bytes()).hexdigest() for s in ['render','warm']]
    pixels=0
    for record,n in cases():
        key=f"{record['id']}_{n}"
        row=report['cases'][key]
        assert row['meta']['digests']==digests
        assert row['meta'].get('chunk_max',0)<=3
        with np.load(root/'output'/f'{key}.npz') as arrays:
            out,m,ref=arrays['v2'],arrays['valid'],arrays['warp']
            _,h,w,_=out.shape
            assert np.array_equal(out[m],ref[m])
            assert m.sum()==row['protected']
            pixels+=row['protected']
            if record['domain']=='sim':
                gt=arrays['target']
                for subset,label in [(~m,'hole'),(arrays['occluded'],'occ')]:
                    e=abs(out[subset].astype('int16')-gt[subset]).mean()
                    assert abs(e-row['stats']['v2'][label])<1e-5
            else:
                assert 'target' not in arrays.files
                assert row['meta']['hidden']['count']>0
                assert 'mae' not in row['stats']['v2']
        cols,ny,width,height=row['grid']
        for v in row['keys']:
            im=cv2.imread(str(media/f'{key}_{v}.webp'))
            assert im.shape==(height*ny,width*cols,3)
        video(media/f'{key}.mp4',n,h,w,20)
        video(media/f'{key}_compare.mp4',n,2*(h+26),2*w,4 if n==9 else 10)
        print('PASS',key,flush=True)
    print('PASS 62 videos. Protected RGB matches in',pixels,'projected pixels',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='holes')
    p.add_argument('--only',choices=['train','results'])
    args=p.parse_args()
    folder=ROOT/'runs'/args.run
    if args.only!='results':checkpoint(folder,split())
    if args.only!='train':results(folder)

