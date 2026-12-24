"""Frozen V4 comparisons against the exact previous RGB predictions."""
import time
import json
import numpy as np
import torch
from v3_evaluate import cases,read
from v4_network import ROOT,V3,byte
from v4_render import models,prepare,inputs

METHODS=('v2','v3','single','fixed','blind','short','v4')


def baseline(name):
    with np.load(V3/'eval'/(name+'.npz')) as a:
        return dict(v2=a['v2'],v3=a['distill'],warp=a['warp'],valid=a['valid'])


@torch.inference_mode()
def run(nets,r,d):
    motion,net=nets
    k=r['K']
    n=r['frames']
    name=r['id']
    out=baseline(name)
    # For older points their motion features also need the preceding frame.
    for mode in (['full','single','fixed','blind'] if n==9 else ['full','short','single','fixed']):
        offset={'single':1,'short':9}.get(mode,25)
        batch=16 if d['src'].shape[2]>500 else 32
        clips=[]
        for i in range(0,n,batch):
            s=max(0,i-offset)
            first=i-s
            c=prepare(motion,inputs(d,slice(s,i+batch)),k,mode)
            valid=c['valid'][first:,0].cpu().numpy()
            assert np.array_equal(valid,out['valid'][i:i+batch])
            pred=byte(net(c)[first:]).numpy()
            assert np.array_equal(pred[valid],out['warp'][i:i+batch][valid])
            piece={'v4' if mode=='full' else mode:pred}
            if mode=='full':
                dyn=c['motion'][first:]
                piece['vehicle']=(dyn[:,0]*255).round().byte().cpu().numpy()
                piece['velocity']=(dyn[:,1:3]*8).round().to(torch.int8).permute(0,2,3,1).cpu().numpy()
                piece['age']=c['age'][first:].cpu().numpy()
                assert not piece['age'][valid].any()
                if i==0 and name in ('cross_000','avenue_0000','city832','fresh','sim50504'):
                    end=4 if n==9 else min(26,batch//2+10,batch-2)
                    shifted={key:x.clone() for key,x in inputs(d,slice(0,batch)).items()}
                    for x in shifted.values():x[end:]=x[:1]
                    alt=byte(net(prepare(motion,shifted,k))).numpy()
                    assert np.array_equal(alt[:end],pred[:end]),'future leak'
                    out['prefix']=end
            clips.append(piece)
            del c
        for key in clips[0]:out[key]=np.concatenate([x[key] for x in clips])
    return out


if __name__=='__main__':
    nets=models()
    start=time.monotonic()
    for r in cases():
        d=read(r)
        out=run(nets,r,d)
        path=ROOT/'eval'/(r['id']+'.npz')
        with path.with_suffix('.part').open('wb') as f:np.savez(f,**out)
        path.with_suffix('.part').replace(path)
        holes=~out['valid']
        def mae(k):return round(float(np.abs(out[k][holes].astype('int16')-d['target'].numpy()[holes]).mean()),3)
        print(r['id'],[mae(k) for k in ('v2','v3','v4')] if 'target' in d else 'road',
              'memory',round(float((out['age'][holes]>0).mean()),3),'elapsed',round(time.monotonic()-start,2))
    print('complete')
