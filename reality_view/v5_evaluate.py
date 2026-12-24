"""Causal sequential evaluation. No simulated labels enter the pipeline."""
import time
import json
import torch
import numpy as np
from v3_evaluate import read,cases as previous
from v4_render import track
from v4_network import observations,pair
from v5_motion import ROOT,V4,road,regions,errors,load,Motion
from v5_engine import models,Scene,inputs,byte,candidates

METHODS=('v4','raw','local','untracked','v5')


def cases():
    yield from previous()
    yield from json.loads((ROOT/'extra.json').read_text())


def data(r):
    if r['id'].startswith('hold_'):
        obj=torch.load(ROOT/'extra'/(r['id']+'.pt'),weights_only=True,mmap=True)
        assert obj['meta']==r
        return obj
    return read(r)


def reference(r,d):
    if r['id'].startswith('hold_'):return d['v4'].numpy(),d['z_target'].isfinite().numpy()
    with np.load(V4/'eval'/(r['id']+'.npz')) as old:return old['v4'],old['valid']


@torch.inference_mode()
def replay(nets,source,k,mode='full'):
    state=Scene()
    parts=[]
    for i in range(len(source['src'])):
        f,valid,info=candidates(nets,inputs(source,slice(i,i+1)),k,state,mode)
        out=nets[2](f,valid)
        pred=byte(out).numpy()
        entry={'v5' if mode=='full' else mode:pred}
        if mode=='full':
            entry.update(raw=byte(f[...,:3].permute(0,3,1,2)).numpy(),valid=valid[:,0].cpu().numpy(),
                         ids=info['ids'],tracks=info['rows'],age=info['age'].cpu().numpy())
        parts.append(entry)
    return {name:np.concatenate([p[name] for p in parts]) for name in parts[0]}


@torch.inference_mode()
def audit(nets):
    rows=[]
    old=load(Motion(),'motion')
    for r in json.loads((ROOT/'real.json').read_text()):
        if r['split']!='test':continue
        x,m=road(r)
        row=dict(name=r['id'],group=r['group'],car_count=int(m[0].sum()))
        for name,net in [('v4',old),('v5',nets[0])]:
            _,v=errors(net,(x,m))
            pos,road_rate,low=v.tolist()
            row[name]=dict(hit=pos if row['car_count'] else None,road=road_rate,lower=low)
        rows.append(row)
    assert len(rows)==12
    (ROOT/'audit.json').write_text(json.dumps(rows,indent=2))


def main():
    nets=models()
    audit(nets)
    start=time.monotonic()
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",type=int,default=0)
    for r in list(cases())[parser.parse_args().start:]:
        name=r['id']
        d=data(r)
        obs=inputs(d)
        pred=replay(nets,obs,r['K'])
        pred['v4'],mask=reference(r,d)
        assert np.array_equal(pred['valid'],mask)
        for mode in ('local','untracked'):
            pred.update(replay(nets,obs,r['K'],mode))
        for key in METHODS:assert np.array_equal(pred[key][mask],pred['v4'][mask]),(name,key)
        if name in ('cross_000','avenue_0000','city832','fresh','sim50504','hold_32'):
            end=4 if len(mask)==9 else 27
            short=replay(nets,inputs(obs,slice(0,end)),r['K'])
            for key in ('v5','ids','tracks','age'):
                assert np.array_equal(pred[key][:end],short[key]),(name,key)
            pred['prefix']=end
        path=ROOT/'eval'/(name+'.npz')
        with path.with_suffix('.part').open('wb') as f:np.savez(f,**pred)
        path.with_suffix('.part').replace(path)
        holes=~mask
        print(name,'old map %',round(float((pred['age'][holes]>24).mean())*100,3),
              'elapsed',round(time.monotonic()-start,1))
    print('complete')


if __name__=='__main__':main()
