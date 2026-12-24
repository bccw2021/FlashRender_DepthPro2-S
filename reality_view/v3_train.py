"""Matched fine-tunes, same samples and order, with and without soft RGB supervision."""
import argparse
import hashlib
import json
import random
import time
import torch
from safetensors.torch import save_file,load_file
from v3_model import ROOT,V2,Student,features

OUT=ROOT/'student'


def load(path):
    return torch.load(path,weights_only=True,mmap=True,map_location='cpu')


def samples():
    a=json.loads((V2/'pairs.json').read_text())
    c=json.loads((ROOT/'cross.json').read_text())
    allrows=a+c
    for key in ('group','source_sha256','target_sha256'):
        assert len({r[key] for r in allrows})==len(allrows)
    val=[r for r in allrows if r['split']=='val']
    warm=[r for r in allrows if r['split']=='train']
    paired=a[32:96]+c[32:64]
    assert (len(val),len(warm),len(paired))==(32,1256,96)
    assert all(r['split']=='train' for r in paired)
    random.Random(1214).shuffle(warm)
    finetune=[]
    for i in range(3):
        random.Random(285+i).shuffle(paired)
        finetune+=paired
    return val,warm,finetune


def scene(r):
    directory=ROOT/'cross' if r['id'].startswith('cross') else V2/'pairs'
    d=load(directory/(r['id']+'.pt'))
    assert d['meta']==r
    return d


def rgb(x):
    return x.cuda().permute(0,3,1,2).float()/255


def teacher(r):
    assert r['split']=='train'
    if r['id'].startswith('cross'):
        p=load(ROOT/'priors'/(r['id']+'.pt'))
        assert p['meta']==r
    else:
        p=load(V2/'priors'/(r['id']+'_9.pt'))
        assert p['meta']['source']==r['source_sha256'] and p['meta']['split']=='train'
    return rgb(p['raw'])


def l1(err,mask):
    return (err.abs().mean(1,keepdim=True)*mask).sum()/mask.sum().clamp_min(1)


def objective(net,r,distill):
    d=scene(r)
    c=features(d,r['K'])
    pred=net(c)
    target=rgb(d['target'])
    e=pred-target
    m=(~c['valid']).float()
    rec=l1(e,m)
    ghost=rec
    obj=rec
    if 'ghost' in d:
        ghost=l1(e,m*d['ghost'].cuda()[:,None])
        obj=l1(e,m*d['actor'].cuda()[:,None])
    dt=l1(e.diff(dim=0),torch.maximum(m[1:],m[:-1]))
    edge=sum(l1(e.diff(dim=dim),torch.maximum(m.narrow(dim,0,m.size(dim)-1),
                                              m.narrow(dim,1,m.size(dim)-1))) for dim in (2,3))
    loss=rec+.18*dt+.15*edge
    if 'ghost' in d:loss=loss+.65*ghost+.25*obj
    kd=loss.new_zeros(())
    if distill:
        raw=teacher(r)
        confidence=torch.exp(-(raw-target).abs().mean(1,keepdim=True)/.10)
        kd=l1(pred-raw,m*(.05+confidence))
        loss=loss+.25*kd
    return loss,torch.stack([rec,ghost,obj,dt,edge,kd]).detach()*255


@torch.no_grad()
def validate(net,val):
    net.eval()
    values=torch.stack([objective(net,r,False)[1] for r in val])
    cross=[i for i,r in enumerate(val) if 'actor' in r]
    hole,dt=values[:,[0,3]].mean(0).tolist()
    risk,actor=values[cross,1:3].mean(0).tolist()
    net.train()
    return dict(score=hole+.4*risk+.15*actor+.15*dt,hole=hole,risk=risk,actor=actor,dt=dt)


def train(stage,queue,val,resume):
    n=len(queue)
    warm=stage=='warm'
    path=OUT/(stage+'.pt')
    digest=hashlib.sha256(json.dumps(queue,sort_keys=True).encode()).hexdigest()
    torch.manual_seed(908)
    net=Student().to('cuda',memory_format=torch.channels_last)
    if not warm:net.load_state_dict(load_file(OUT/'warm.safetensors'))
    opt=torch.optim.AdamW(net.parameters(),lr=.00065 if warm else .00012,weight_decay=.001,fused=True)
    start,best,history=0,1.e9,[]
    journal=OUT/(stage+'.jsonl')
    if resume and path.exists():
        saved=load(path)
        assert digest==saved['digest']
        start,best,history=saved['step'],saved['best'],saved['history']
        net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['optimizer'])
        assert len(history)==start
    print(stage,n,'parameters',sum(p.numel() for p in net.parameters()),'resume',start)
    begin=time.monotonic()
    for step in range(start+1,n+1):
        r=queue[step-1]
        opt.zero_grad(set_to_none=True)
        loss,stats=objective(net,r,stage=='distill')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        row=dict(step=step,id=r['id'],loss=loss.item(),grad=grad.item(),
                 **dict(zip(('hole','risk','actor','dt','edge','teacher'),stats.tolist())))
        check=step%(314 if warm else 96)==0 or step==n
        if check:
            row['val']=v=validate(net,val)
            if v['score']<best:
                best=v['score']
                save_file({k:x.contiguous() for k,x in net.state_dict().items()},OUT/(stage+'.safetensors'),
                          metadata=dict(stage=stage,step=str(step),queue_sha=digest,score=str(best)))
            print(stage,step,'val',v)
        if step in (1,5) or not step%50 or check:
            print(stage,step,r['id'],round(loss.item(),5),'kd',round(row['teacher'],3),
                  'elapsed',round(time.monotonic()-begin,2))
        history.append(row)
        if not step%50 or check:
            torch.save(dict(step=step,net=net.state_dict(),optimizer=opt.state_dict(),best=best,
                            history=history,digest=digest),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            journal.write_text(''.join(json.dumps(o)+'\n' for o in history))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    val,warm,paired=samples()
    for stage in ('warm','control','distill'):
        train(stage,warm if stage=='warm' else paired,val,args.resume)
    for stage in ('control','distill'):
        last=load(OUT/(stage+'.pt'))
        assert last['step']==len(paired)
        save_file({k:x.contiguous() for k,x in last['net'].items()},OUT/(stage+'_last.safetensors'),
                  metadata=dict(stage=stage,step=str(last['step']),queue_sha=last['digest']))
    print('complete')

