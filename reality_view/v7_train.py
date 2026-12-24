"""Matched-budget experiments on simulated pairs, real cameras and both."""
import random
import json
import time
import numpy as np
import torch
from safetensors.torch import save_file
from v7_common import load,ROOT
from v7_net import network,active,fetch,OUT,STAGES

STEPS=1152


def stream(rows,seed):
    rng=random.Random(seed)
    pool=rows[:]
    while True:
        rng.shuffle(pool)
        yield from pool


def weighted(err,mask):
    return ((err.abs().mean(1,True)*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)).mean()


def objective(net,rows,augment=False):
    x=fetch(rows,'x')
    target=fetch(rows,'y')
    if augment:
        # Reflect paired geometry together, swapping the side views.
        x=torch.cat([x[:,:7],x[:,14:21],x[:,7:14],x[:,21:]],1).flip(3)
        target=target.flip(3)
    rgb,_=net(x)
    e=rgb-target
    valid=active(x).float()
    weight=valid*(1+.5*(x[:,4:5]==0).float())
    photo=weighted(e,weight)
    edge=weighted(e.diff(dim=2),weight[:,:,1:]*valid[:,:,:-1])+weighted(e.diff(dim=3),weight[:,:,:,1:]*valid[:,:,:,:-1])
    return photo+.11*edge,weighted(e,valid).detach()*255


@torch.no_grad()
def validate(net,pools):
    net.eval()
    result={}
    for name,rows in pools.items():
        result[name]=float(torch.stack([objective(net,rows[i:i+4])[1] for i in range(0,len(rows),4)]).mean())
    net.train()
    result['score']=sum(result.values())/len(result)
    return result


def train(stage):
    torch.manual_seed(7104)
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.001,fused=True)
    streams={}
    val={}
    for domain in (('real','sim') if stage=='joint' else (stage,)):
        docs=load(domain)
        pool=[r for r in docs if r['split']=='train']
        streams[domain]=stream(pool,714)
        val[domain]=[r for r in docs if r['split']=='val']
    start=time.monotonic()
    best=float('inf')
    with (OUT/(stage+'.jsonl')).open('w') as log:
        for step in range(1,STEPS+1):
            rows=[next(it) for it in streams.values() for _ in range(4//len(streams))]
            assert all(r['split']=='train' for r in rows)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.0012*(1-.94*step/STEPS)
            loss,mae=objective(net,rows,step%2==0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            rec=dict(step=step,ids=[r['id'] for r in rows],loss=loss.item(),active_mae=mae.item())
            if step%288==0:
                rec['val']=v=validate(net,val)
                print(stage,'validation',step,v)
                if v['score']<best:
                    best=v['score']
                    save_file({k:a.contiguous() for k,a in net.state_dict().items()},OUT/(stage+'.safetensors'),
                              metadata=dict(stage=stage,step=str(step),score=str(best)))
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            if step in (1,10,STEPS) or step%100==0:
                print(stage,step,round(rec['loss'],5),'elapsed',round(time.monotonic()-start,2))
                log.flush()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=STAGES)
    choice=parser.parse_args().stage
    for name in ([choice] if choice else STAGES):train(name)
    print('complete')
