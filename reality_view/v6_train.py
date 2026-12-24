"""Second pass: optimize the layered geometry adapter on paired simulated targets."""
import argparse
import json
import random
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from v6_common import OUT,read,dataset
from v6_engine import models,inputs,prepare
from v3_train import rgb,l1


def loss(nets,r,start,length=5):
    d=read(r)
    cut=slice(start,start+length)
    p,_=prepare(nets,inputs(d,cut),r['K'])
    out,inv,logit=nets[-1](p)
    holes=(~p[3]).float()
    vehicle=(d['goal'][cut,None].cuda()>=3).float()
    z=d['goal_z'][cut,None].cuda().float()
    err=out-rgb(d['target'][cut])
    appearance=l1(err,holes)
    body=l1(err,holes*vehicle)
    depth=l1(inv-(5/z).clamp(.01,1.4),holes)
    dt=l1(err.diff(dim=0),torch.maximum(holes[1:],holes[:-1]))
    edge=(l1(err.diff(dim=2),torch.maximum(holes[:,:,1:],holes[:,:,:-1]))+
          l1(err.diff(dim=3),torch.maximum(holes[:,:,:,1:],holes[:,:,:,:-1])))*.5
    seg=F.binary_cross_entropy_with_logits(logit,vehicle,reduction='none')
    occlusion=.25*l1(seg,holes*(1+2*vehicle))
    score=appearance+1.5*body+.8*depth+.8*dt+.5*edge+.5*occlusion
    record=torch.stack([score,appearance,body,depth,dt,edge,occlusion]).detach()
    return score,record


@torch.no_grad()
def validate(nets,records):
    nets[-1].eval()
    result=torch.stack([loss(nets,r,2)[1] for r in records]).mean(0).tolist()
    return dict(zip(('score','rgb','body','depth','dt','edge','occlusion'),result))


def train(resume):
    torch.manual_seed(671)
    nets=models(train=True)
    net=nets[-1]
    print('layer',sum(p.numel() for p in net.parameters()))
    train=dataset('train')
    val=dataset('val')
    rng=random.Random(667)
    rng.shuffle(train)
    windows=[rng.randrange(5) for r in train]
    opt=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.001,fused=True)
    best=1e8
    first=0
    start=time.monotonic()
    path=OUT/'layer.resume'
    history=OUT/'layer.jsonl'
    if resume:
        ck=torch.load(path,weights_only=True,map_location='cuda')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        best=ck['best']
        first=ck['step']
        history.write_text(''.join(history.read_text().splitlines(True)[:first]))
    with history.open('a' if resume else 'w') as f:
        for i in range(first+1,len(train)+1):
            r=train[i-1]
            net.train()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00125*(1-.94*i/len(train))
            value,record=loss(nets,r,windows[i-1])
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=i,id=r['id'],start=windows[i-1],loss=value.item())
            if i%384==0:
                scores=validate(nets,val)
                print('validation',i,scores)
                row['validation']=scores
                if scores['score']<best:
                    best=scores['score']
                    save_file({k:w.contiguous() for k,w in net.state_dict().items()},OUT/'layer.safetensors',
                              metadata=dict(step=str(i),score=str(best)))
            f.write(json.dumps(row)+'\n')
            if i%50==0 or i in (1,5,10,len(train)):
                print(i,r['id'],round(row['loss'],5),round(time.monotonic()-start,1))
                f.flush()
            if i%192==0:
                f.flush()
                torch.save(dict(step=i,best=best,model=net.state_dict(),optimizer=opt.state_dict()),OUT/'resume.part')
                (OUT/'resume.part').replace(path)
    print('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    train(parser.parse_args().resume)
