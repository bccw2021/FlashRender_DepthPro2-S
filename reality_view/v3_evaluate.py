"""Held-out evaluation and causal checks. No target or simulator mask enters inference."""
import hashlib
import json
import time

import numpy as np
import torch
from v3_model import ROOT,V2,model,features,byte,INPUT_KEYS
from v3_train import scene,load

OLD=V2/'runs/holes/output'
METHODS=('v2','single','no_history','ungated','unsafe_planes','control_best','control','distill')


def cases():
    for index in (ROOT/'cross.json',V2/'pairs.json',V2/'clips/manifest.json'):
        for r in json.loads(index.read_text()):
            if r['split']=='test':yield r


def read(r):
    d=scene(r) if r['frames']==9 else load(V2/'clips'/(r['id']+'.pt'))
    assert d['meta']==r
    assert hashlib.sha256(d['src'].numpy().tobytes()).hexdigest()==r['source_sha256']
    return d


def old(r):
    if r['id'].startswith('cross'):
        data=load(ROOT/'priors'/(r['id']+'.pt'))
        assert data['meta']==r
        return data['v2'].numpy()
    key=r['id']+'_'+str(r['frames'])
    assert json.loads((OLD/(key+'.json')).read_text())['source_hash']==r['source_sha256']
    with np.load(OLD/(key+'.npz')) as a:return a['v2']


@torch.inference_mode()
def evaluate(nets,r,d):
    name=r['id']
    k=r['K']
    n=r['frames']
    data={key:d[key] for key in INPUT_KEYS}
    assert set(data)==set(INPUT_KEYS)
    result={}
    configs=('full','single','no_history','ungated','unsafe_planes') if n==9 or name=='fresh' else ('full',)
    for mode in configs:
        split=18 if data['src'].shape[2]<800 else 12
        cache=[]
        for lo in range(0,n,split):
            start=max(0,lo-9)
            c=features(data,k,slice(start,lo+split),mode)
            sl=slice(lo-start,None)
            out={}
            if mode=='full':
                out['distill']=byte(nets['distill'](c)[sl])
                out['valid']=c['valid'][sl,0].cpu()
                out['warp']=byte(c['known'][sl])
                out['history']=(c['confidence'][sl,0]>0).cpu()
                out['reject']=c['rejected'][sl,0].cpu()
                if len(configs)>1:
                    for branch in ('control','control_best'):
                        out[branch]=byte(nets[branch](c)[sl])
            else:
                out[mode]=byte(nets['distill'](c)[sl])
            cache.append(out)
            del c
        for key in cache[0]:result[key]=torch.cat([p[key] for p in cache]).numpy()
    result['v2']=old(r)
    mask=result['valid']
    for name2 in METHODS:
        if name2 in result:
            assert np.array_equal(result[name2][mask],result['warp'][mask]),(name,name2)
    if name in ('cross_000','avenue_0000','fresh','city832'):
        # Change every future RGB-D frame and pose, keep the batch shape unchanged.
        length=min(n,12)
        end=length//2
        changed={key:data[key][:length].clone() for key in INPUT_KEYS}
        for x in changed.values():x[end:]=x[0:1]
        a=byte(nets['distill'](features(data,k,slice(0,length))))[:end]
        b=byte(nets['distill'](features(changed,k)))[:end]
        assert torch.equal(a,b),'future leak'
        result['causal_prefix']=end
    return result


if __name__=='__main__':
    # Match optimizer updates regardless of which checkpoint wins on validation.
    nets={'distill':model('distill_last'),'control_best':model('control'),'control':model('control_last')}
    start=time.monotonic()
    for r in cases():
        d=read(r)
        out=evaluate(nets,r,d)
        path=ROOT/'eval'/(r['id']+'.npz')
        with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**out)
        path.with_suffix('.tmp').replace(path)
        holes=~out['valid']
        def mae(key):
            return round(float(np.abs(out[key][holes].astype('int16')-d['target'].numpy()[holes]).mean()),2)
        print(r['id'],'history/hole',round(float(out['history'][holes].mean()),4),
              'v2 / v3', [mae(k) for k in ('v2','distill')] if 'target' in d else 'road',
              'elapsed',round(time.monotonic()-start,2))
    print('complete')

