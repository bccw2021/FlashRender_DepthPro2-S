"""Train the missing-pixel decoder in two stages, with independent validation."""
import argparse
import hashlib
import json
import math
import random
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from v2_data import ROOT, MID, read
from v2_model import HoleDecoder,Perceptual,prepare,losses,rgb


def save(state,path):
    temp=path.with_suffix('.tmp')
    torch.save(state,temp)
    temp.replace(path)


def batch(r, with_render, step):
    is_road=r['domain']=='road'
    d=(torch.load(MID/'pairs'/(r['id']+'.pt'),map_location='cpu',weights_only=True,mmap=True)
       if is_road else read(r))
    assert d['meta']==r
    prior=None
    if with_render:
        priorfile=ROOT/'priors'/(r['id']+'_9.pt')
        prior=torch.load(priorfile,weights_only=True,map_location='cpu')
        meta=prior['meta']
        assert meta['split']==r['split'] and meta['source']==r['source_sha256']
        assert meta['weights']==hashlib.sha256((MID/'mid_v1/geometry_adapter.safetensors').read_bytes()).hexdigest()
        prior=prior['raw']
    drop=None
    target=rgb(d['target'])
    supervised=torch.ones_like(target[:,:1],dtype=torch.bool)
    if is_road:
        supervised=d['z_target'].isfinite()[:,None].cuda()
        # Artificial moving holes: the original real unobserved region is never a label.
        g=torch.Generator().manual_seed(8000+step)
        noise=torch.rand((1,1,6,10),generator=g)
        cover=F.interpolate(noise,size=target.shape[-2:],mode='bicubic',align_corners=False)
        drop=torch.cat([cover.roll(i*2,3)<.35 for i in range(len(target))],0)
        target=torch.where(supervised,target,.5)
    cond=prepare(d['src'],d['uv'],d['z_target'],r['K'],prior,drop)
    mask=(~cond['valid'])&supervised
    assert mask.any()
    return cond,target,mask.float(),supervised.float()


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(8401)
    rng=random.Random(8401)
    root=ROOT/'runs'/args.run
    root.mkdir(exist_ok=True,parents=True)
    sim=json.loads((ROOT/'pairs.json').read_text())
    val=[r for r in sim if r['split']=='val']
    pool=[r for r in sim if r['split']=='train']
    road=[r for r in json.loads((MID/'pairs.json').read_text())
          if r['domain']=='road' and r['split']=='train']
    condition=args.stage=='render'
    if condition:
        pool,road,epochs,lr=pool[:64],road[:16],4,.00045
    else:
        epochs,lr=1,.0015
        road=road*2
    queue=[]
    for _ in range(epochs):
        seq=pool+road
        rng.shuffle(seq)
        queue+=seq
    assert len(val)==16 and all(r['split']=='train' for r in queue)
    n=len(queue)
    digest=hashlib.sha256((ROOT/'pairs.json').read_bytes()).hexdigest()
    net=HoleDecoder().cuda().to(memory_format=torch.channels_last)
    feat=Perceptual().cuda().eval()
    assert not any(p.requires_grad for p in feat.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    journal=root/f'{args.stage}.jsonl'
    best_file=root/f'{args.stage}_best.pt'
    latest=root/f'{args.stage}_last.pt'
    best=float('inf')
    start=0
    if args.resume:
        state=torch.load(latest,map_location='cpu',weights_only=True)
        assert state['digest']==digest and state['stage']==args.stage
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        start=state['step']
        best=state['best']
        logs=[line for line in journal.read_text().splitlines() if json.loads(line)['step']<=start]
        journal.write_text('\n'.join(logs)+'\n')
    else:
        if latest.exists():raise ValueError('Use --resume or a new run directory')
        if condition:
            old=torch.load(root/'warm_best.pt',map_location='cpu',weights_only=True)
            assert old['digest']==digest
            net.load_state_dict(old['net'])
        journal.write_text('')

    def log(**row):
        with journal.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if row['event']!='train' or row['step']%25==0 or row['step']<=2:print(row,flush=True)

    def checkpoint(step):
        return dict(step=step,stage=args.stage,best=best,digest=digest,
                    net=net.state_dict(),optimizer=opt.state_dict())

    @torch.no_grad()
    def validate(step):
        nonlocal best
        net.eval()
        scores=[]
        for r in val:
            data,target,m,s=batch(r,condition,step)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p,w=net(data)
                obj,parts=losses(p,target,m,s,feat)
            scores.append(torch.cat([obj[None],parts]))
        mean=torch.stack(scores).mean(0).cpu().tolist()
        score=mean[0]
        assert math.isfinite(score)
        if score<best:
            best=score
            save(checkpoint(step),best_file)
            save_file({k:v.contiguous() for k,v in net.state_dict().items()},root/(args.stage+'.safetensors'),
                      metadata=dict(digest=digest,step=str(step),stage=args.stage))
        log(event='val',step=step,loss=score,components=mean[1:],best=best)
        net.train()

    print('stage',args.stage,'steps',n,'parameters',sum(p.numel() for p in net.parameters()))
    if not start:validate(0)
    begin=time.monotonic()
    for j in range(start,n):
        step=j+1
        r=queue[j]
        opt.zero_grad(set_to_none=True)
        current_lr=lr*(.16+.84*(math.cos(math.pi*j/n)+1)/2)*min(1.,step/15.)
        opt.param_groups[0]['lr']=current_lr
        d,gt,m,s=batch(r,condition,step)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,w=net(d)
            obj,parts=losses(pred,gt,m,s,feat)
            obj=obj*(.6 if r['domain']=='road' else 1.)
        obj.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if j==start:
            assert norm>0 and all(a.grad is None for a in feat.parameters())
            assert torch.equal(pred.detach()*d['valid'],d['known'])
        opt.step()
        log(event='train',step=step,id=r['id'],domain=r['domain'],lr=current_lr,loss=float(obj.detach()),
            components=parts.cpu().tolist(),grad=float(norm),flash=float((w[:,0:1]*m).sum().detach()/m.sum()),
            elapsed=round(time.monotonic()-begin,2),GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
        if step%(80 if condition else 266)==0 or step==n:validate(step)
        if step%25==0 or step%(80 if condition else 266)==0 or step==n:save(checkpoint(step),latest)
    print('done',args.stage,n,best)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('warm','render'))
    p.add_argument('--run',default='holes')
    p.add_argument('--resume',action='store_true')
    train(p.parse_args())

