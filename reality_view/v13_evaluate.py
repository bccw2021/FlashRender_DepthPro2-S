"""Test video generation on new cameras and frozen legacy comparisons."""
import argparse
import time
import numpy as np
import torch
from v12_vision import OUT as OLD,WEIGHTS,sha
from v13_pairs import OUT,load,save
from v13_model import models,restore,example,compose,sample,decode,as_rgb

MAIN=['v12','v13','raw','student']
EXTRA=['static','shift']


def variants(r):
    return MAIN+EXTRA if (r.get('view')=='mid' or r['domain']=='road') else MAIN


def check_links():
    t,s=load('train'),load('distill')
    assert len(t['steps'])==48 and len(s['steps'])==24
    assert t['links']['pairs']==sha(OUT/'pairs.json')
    assert t['links']['blocks']==sha(WEIGHTS/'blocks.safetensors')
    assert t['links']['vision']==sha(WEIGHTS/'vision.safetensors')
    assert t['best']['sha256']==s['teacher']==sha(OUT/'weights/motion.safetensors')
    assert s['best']['sha256']==sha(OUT/'weights/single.safetensors')
    return dict(**t['links'],motion=s['teacher'],single=s['best']['sha256'],seed=0)


@torch.no_grad()
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    cfg=check_links()
    records=[r for r in load('pairs') if r['split']=='test']
    assert len(records)==28
    if args.resume:assert load('eval/config')==cfg
    save('eval/config',cfg)
    bundle=models()
    pipe=bundle[0]
    teacher,student=restore('motion'),restore('single')
    for r in records:
        name=r['id']
        path=OUT/'eval'/(name+'.npz')
        key='eval/'+name
        results={}
        info=dict(id=name,config=cfg,timing={},cache=False)
        if args.resume and path.exists() and path.with_suffix('.json').exists():
            meta=load(key)
            if meta['config']==cfg and meta['digest']==sha(path) and meta['id']==name:
                if 'view' in r or 'replay_bf16_mae' in meta:
                    print('verified',name)
                    continue
                # Migrate the original BF16-cache comparison to uniform FP32 quantization.
                with np.load(path) as saved:
                    results={k:saved[k] for k in saved.files if k!='v12'}
                info['timing']=meta['timing']
        inputs=example(bundle,r,supervised=False)
        for label in variants(r):
            if label in results:continue
            net=None if label=='v12' else (student if label=='student' else teacher)
            c,res,_=compose(inputs,net,**({label:True} if label in EXTRA else {}))
            torch.cuda.synchronize()
            start=time.monotonic()
            steps=1 if label in ('raw','student') else 4
            z=sample(pipe,c,res,0,steps)
            torch.cuda.synchronize()
            seconds=time.monotonic()-start
            rgb=decode(pipe,z)
            assert torch.isfinite(rgb).all()
            results[label]=as_rgb(pipe,rgb)
            assert results[label].shape==(9,256,416,3)
            info['timing'][label]=[seconds,time.monotonic()-start]
            if label=='v12' and 'view' not in r:
                with np.load(OLD/'eval'/(name+'.npz')) as old:
                    legacy=old['full'].astype(np.int16)
                    info['replay_mae']=float(np.abs(results[label]-legacy).mean())
                    info['replay_bf16_mae']=float(np.abs(as_rgb(pipe,rgb.bfloat16())-legacy).mean())
                    print('replay',name,info['replay_mae'],info['replay_bf16_mae'])
        tmp=path.with_suffix('.partial.npz')
        np.savez(tmp,**results)
        tmp.replace(path)
        info['digest']=sha(path)
        save(key,info)
        print(name,{k:round(v[0],3) for k,v in info['timing'].items()})
    print('complete',len(records))


if __name__=='__main__':run()
