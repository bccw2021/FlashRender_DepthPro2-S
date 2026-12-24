"""Shared offline training loop. Masks never enter the inference code."""
import argparse
import json
import time
import hashlib
import random
import numpy as np
import torch
from safetensors.torch import save_file
from v3_train import samples,scene
from v4_network import OUT,ROOT


def labels(r):
    with np.load(ROOT/'labels'/(r['id']+'.npz')) as a:
        assert a['hash'].item()==r['source_sha256'] and a['target_hash'].item()==r['target_sha256']
        return [torch.from_numpy(a[k]).cuda() for k in ('source','target','velocity')]


def fit(stage,net,objective,lr,epochs=1):
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    val,warm,_=samples()
    interval=314
    if stage=='refine':
        warm=[r for r in warm if 'actor' in r]+[r for r in warm if 'actor' not in r][:256]
        interval=128
    queue=[]
    for epoch in range(epochs):
        random.Random(1829+epoch).shuffle(warm)
        queue+=warm
    assert all(r['split']=='train' for r in queue)
    digest=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
    net=net.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001,fused=True)
    ckpt=OUT/(stage+'.pt')
    logs=[]
    best=1e9
    if args.resume and ckpt.is_file():
        state=torch.load(ckpt,weights_only=True,map_location='cpu')
        assert state['digest']==digest
        logs,best=state['logs'],state['best']
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
    print(stage,'steps',len(queue),'resume',len(logs),'params',sum(p.numel() for p in net.parameters()))
    t=time.monotonic()
    for i,r in enumerate(queue[len(logs):],len(logs)+1):
        opt.param_groups[0]['lr']=lr*(.12+.88*(1-i/len(queue))**.75)*min(1,i/30)
        opt.zero_grad(set_to_none=True)
        loss,stats=objective(net,scene(r),r,labels(r))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        item=dict(step=i,id=r['id'],loss=loss.item(),grad=grad.item(),**{k:x.item() for k,x in stats.items()})
        check=i%interval==0 or i==len(queue)
        if check:
            net.eval()
            with torch.no_grad():
                values=[objective(net,scene(v),v,labels(v))[1] for v in val]
                scores={k:torch.stack([a[k] for a in values]).mean().item() for k in values[0]}
            item['validation']=scores
            print('validation',i,scores)
            if scores['score']<best:
                best=scores['score']
                temp=OUT/(stage+'.tmp')
                save_file({k:v.contiguous() for k,v in net.state_dict().items()},temp,
                          metadata=dict(digest=digest,step=str(i),score=str(best)))
                temp.replace(OUT/(stage+'.safetensors'))
            net.train()
        logs.append(item)
        if i%100==0 or i in (1,5) or check:
            print(i,r['id'],round(loss.item(),5),round(time.monotonic()-t,1))
            torch.save(dict(digest=digest,net=net.state_dict(),opt=opt.state_dict(),logs=logs,best=best),ckpt.with_suffix('.part'))
            ckpt.with_suffix('.part').replace(ckpt)
            ckpt.with_suffix('.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in logs))
    print('complete',stage,best)

