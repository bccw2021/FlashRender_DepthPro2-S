"""Adapt V4 motion logits using only marked training trips and independent simulated labels."""
import json
import time
import random
import torch
import numpy as np
from safetensors.torch import save_file,load_file
from v4_network import pair,observations,Motion,ROOT as V4,load
from v3_train import samples,scene
from v4_fit import labels
from v4_motion import objective
from v5_regions import regions

ROOT=V4.parent/'mid_v5'
OUT=ROOT/'weights'


def network():
    net=Motion()
    net.load_state_dict(load_file(OUT/'motion.safetensors'))
    return net.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)


def road(r):
    d=torch.load(ROOT/'real'/(r['id']+'.pt'),mmap=True,weights_only=True)
    assert d['meta']==r
    x,_=pair(*observations(d,slice(3,5)),r['K'])
    return x[-1:],torch.from_numpy(np.stack(regions(r['id']))).cuda()


def errors(net,d):
    x,m=d
    logits,_=net(x)
    p=(1-logits.softmax(1)[0,0]).clamp(.00001,.99999)
    pos,road,lower=m
    def avg(a,r):return (a*r).sum()/r.sum().clamp_min(1)
    neg=-(1-p).log()
    loss=-avg(p.log(),pos)+.6*avg(neg,road)+.4*avg(neg,lower)
    fg=(p>=.5).float()
    return loss,torch.stack([avg(fg,pos),avg(fg,road),avg(fg,lower)])


@torch.no_grad()
def validate(net,val,real):
    net.eval()
    results=[objective(net,scene(r),r,labels(r))[1] for r in val]
    iou,axis=[torch.stack([v[k] for v in results]).mean().item() for k in ('iou','axis_mae')]
    pos,fp,low=torch.stack([errors(net,d)[1] for d in real]).mean(0).tolist()
    net.train()
    return dict(iou=iou,axis=axis,hit=pos,road=fp,lower=low,score=1-iou+.035*axis+.16*(1-pos)+.09*(fp+low))


if __name__=='__main__':
    torch.manual_seed(848)
    net=load(Motion(),'motion').requires_grad_(True).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.001,fused=True)
    records=json.loads((ROOT/'real.json').read_text())
    real=[(r,road(r)) for r in records if r['split']=='train']
    held=[road(r) for r in records if r['split']=='val']
    assert len(real)==32 and len(held)==4
    val,pool,_=samples()
    order=pool[:640]
    rng=random.Random(884)
    rng.shuffle(real)
    best=1e8
    start=time.monotonic()
    with (OUT/'motion.jsonl').open('w') as f:
        for i,r in enumerate(order,1):
            assert r['split']=='train'
            opt.zero_grad(set_to_none=True)
            sim,stats=objective(net,scene(r),r,labels(r))
            rr,a=real[(i-1)%32]
            real_loss,_=errors(net,a)
            loss=sim+.09*real_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=i,id=r['id'],road=rr['id'],loss=loss.item())
            if i%128==0:
                v=validate(net,val,held)
                print(i,v,'elapsed',round(time.monotonic()-start,1))
                rec['validation']=v
                if v['score']<best:
                    best=v['score']
                    save_file({k:w.contiguous() for k,w in net.state_dict().items()},OUT/'motion.safetensors',
                              metadata=dict(step=str(i),score=str(best)))
            f.write(json.dumps(rec)+'\n')
    print('complete')
