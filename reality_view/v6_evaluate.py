"""All 79 V5 replays plus 48 held-out V6 clips. No labels in the prediction path."""
import time
import json
import hashlib
import argparse
import numpy as np
import torch
import v5_evaluate as old
from v6_engine import models,Scene,prepare,byte,inputs
from v6_common import ROOT,V5,OUT,dataset,read,manifest

METHODS=('v5','prior','depth_off','no_cloud','background','unfiltered','v6')
PREFIX=('city832','fresh','hold_32','hold_16','test_001_crowd','test_002_passing')


def cases():
    return list(old.cases())+dataset('test')+manifest('confirm')


def data(r):
    if r['id'].startswith(('test_','confirm_')):return read(r)
    return old.data(r)


def signature():
    paths=[OUT/(s+'.safetensors') for s in ['front','layer']]
    paths+=[ROOT/'tracks.so',ROOT/'finish.so',ROOT.parents[1]/'reality_view/v6_engine.py']
    return hashlib.sha256(b''.join(s.read_bytes() for s in paths)).hexdigest()


def replay(nets,src,k,full=True):
    state=Scene()
    off=Scene() if full else None
    outputs=[]
    for i in range(len(src['src'])):
        sensor=inputs(src,slice(i,i+1))
        p,info=prepare(nets,sensor,k,state)
        y,depth,mask,unfiltered=nets[-1].stream(p,state)
        m=p[3][:,0].cpu().numpy()
        entry=dict(v6=byte(y).numpy(),valid=m,ids=info['ids'],tracks=info['tracks'],
                   age=info['age'].cpu().numpy(),fg=(mask[:,0].sigmoid()*255).byte().cpu().numpy(),
                   cloud=(p[4][:,4]*255).byte().cpu().numpy(),
                   inv=(depth[:,0]*4096).round().short().cpu().numpy(),
                   corrected=p[5][:,3].half().cpu().numpy())
        if full:
            q,_=prepare(nets,sensor,k,off,mode='depth_off')
            empty=p[:4]+(torch.zeros_like(p[4]),)+p[5:]
            entry.update(prior=byte(p[2]).numpy(),unfiltered=byte(unfiltered).numpy(),
                         no_cloud=byte(nets[-1].stream(empty,state,'no_cloud')[0]).numpy(),
                         background=byte(nets[-1].stream(p,state,'background')[0]).numpy(),
                         depth_off=byte(nets[-1].stream(q,off)[0]).numpy())
        outputs.append(entry)
    return {key:np.concatenate([f[key] for f in outputs]) for key in outputs[0]}


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    nets=models()
    baseline=old.models()
    start=time.monotonic()
    sig=signature()
    for i,r in enumerate(cases(),1):
        key=r['id']
        path=ROOT/'eval'/(key+'.npz')
        if path.exists() and args.resume:
            with np.load(path) as a:
                assert a['signature'].item()==sig
            continue
        d=data(r)
        assert hashlib.sha256(d['src'].numpy().tobytes()).hexdigest()==r['source_sha256']
        src=inputs(d)
        pred=replay(nets,src,r['K'])
        if key.startswith(('test_','confirm_')):
            ref=old.replay(baseline,src,r['K'])
            pred.update(v5=ref['v5'],v5_ids=ref['ids'],v5_tracks=ref['tracks'])
            assert np.array_equal(pred['valid'],ref['valid'])
        else:
            with np.load(V5/'eval'/(key+'.npz')) as ref:
                pred.update(v5=ref['v5'],v5_ids=ref['ids'],v5_tracks=ref['tracks'])
                assert np.array_equal(pred['valid'],ref['valid'])
        m=pred['valid']
        anchor=pred['v5'][m]
        for method in METHODS[1:]:
            assert np.array_equal(pred[method][m],anchor),(key,method)
        if key in PREFIX:
            n=4 if r['frames']==9 else 27
            prefix=replay(nets,inputs(src,slice(0,n)),r['K'],False)
            for name,y in prefix.items():
                assert np.array_equal(y,pred[name][:n]),(key,name)
            pred['prefix']=n
        pred['signature']=sig
        with path.with_suffix('.part').open('wb') as f:np.savez(f,**pred)
        path.with_suffix('.part').replace(path)
        print(i,key,round(time.monotonic()-start,1))
    print('complete',sig)


if __name__=='__main__':main()
