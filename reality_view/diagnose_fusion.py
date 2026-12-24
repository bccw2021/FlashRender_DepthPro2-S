"""Inference-only diagnostic of V13. Run from the project root with PYTHONPATH=."""
import json
import numpy as np
import torch
from v12_vision import ROOT,MID,read
from v13_pairs import OUT,load
from v13_model import models,restore,example,compose,sample,decode,as_rgb
from v13_evaluate import check_links

DEST=ROOT/'fusion_diagnosis'
CASES=('city','night','highway','sim_000')


@torch.no_grad()
def run():
    DEST.mkdir(exist_ok=True)
    bundle=models()
    pipe=bundle[0]
    net=restore('motion')
    meta=dict(weights=check_links(),cases={})
    for name in CASES:
        r=next(r for r in load('pairs') if r['id']==name and r['split']=='test')
        inp=example(bundle,r,supervised=False)
        ctl,geo,_=compose(inp,net)
        clip=read(MID/'cached'/(name+'.pt'))['clip_feature'].cuda()
        with_clip=dict(ctl,clip_feature=clip)
        cases={'base':(dict(with_clip,uve_blocks=None),None),
               'off':(ctl,None),'q25':(ctl,.25*geo),'q50':(ctl,.5*geo),'q75':(ctl,.75*geo),
               'full':(ctl,geo),'restore':(with_clip,geo)}
        frames={}
        stats={'geo_rms':geo.square().mean().sqrt().item(),'pre_rms':[]}
        def before(module,args):
            x=args[0][:,:geo.size(1)].float()
            stats['pre_rms'].append(x.square().mean().sqrt().item())
        for key,(c,g) in cases.items():
            if key=='off':handle=pipe.dit.blocks[0].register_forward_pre_hook(before)
            z=sample(pipe,c,g,0,4)
            if key=='off':handle.remove()
            video=decode(pipe,z)
            frames[key]=as_rgb(pipe,video)
            if key=='base':
                with np.load(ROOT/'fusion_v12/eval'/(name+'.npz')) as old:
                    assert np.array_equal(as_rgb(pipe,video.bfloat16()),old['base'])
            if key=='full':
                with np.load(OUT/'eval'/(name+'.npz')) as old:
                    assert np.array_equal(frames[key],old['v13'])
            print(name,key,flush=True)
        assert len(stats['pre_rms'])==4
        np.savez(DEST/(name+'.npz'),**frames)
        meta['cases'][name]=stats
        (DEST/'run.json').write_text(json.dumps(meta,indent=2))
    print('complete',meta)


if __name__=='__main__':run()
