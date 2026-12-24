"""Train geometry and instance features on the V5 motion encoder."""
import json
import random
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from v4_network import Motion,resize,observations,pair
from v6_common import ROOT,V5,OUT,read,dataset,realset
from v6_regions import regions


class Front(Motion):
    def __init__(self):
        super().__init__()
        # Joint source inverse depth residual, semantic mask and velocities.
        self.head[1]=nn.Conv2d(16,6,1)

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.a(x.contiguous(memory_format=torch.channels_last))
            b=self.b(a)
            c=self.c(b)
            e=self.e(torch.cat([c,resize(self.d(c),c)],1))
            f=self.f(torch.cat([b,resize(e,b)],1))
            out=self.head(torch.cat([a,resize(f,a)],1)).float()
        inv=(x[:,3:4]+.28*out[:,5:].tanh()).clamp(.01,1.25)
        return out[:,:3],out[:,3:5].tanh()*15,inv


def front(train=False):
    net=Front()
    if train:
        weights=load_file(V5/'weights/motion.safetensors')
        for key in ('head.1.weight','head.1.bias'):
            w=weights[key]
            weights[key]=torch.cat([w,torch.zeros_like(w[:1])])
    else:weights=load_file(OUT/'front.safetensors')
    net.load_state_dict(weights)
    return net.to('cuda',memory_format=torch.channels_last).train(train).requires_grad_(train)


def masked(x,m):
    return (x*m).sum()/m.sum().clamp_min(1)


def real(r):
    d=read(r)
    x,_=pair(*observations(d,slice(3,5)),r['K'])
    return x[-1:].clone(),torch.tensor(np.stack(regions(r['id'])),device='cuda')


def objective(net,r,road):
    d=read(r)
    x,_=pair(*observations(d),r['K'])
    # Three uniformly spaced frames; each feature includes its true predecessor.
    x=x[2::3]
    logits,v,inv=net(torch.cat([x,road[0]]))
    select=(slice(2,None,3),slice(1,None,2),slice(1,None,2))
    y=d['labels'][select].cuda()
    cls=(y==3).long()+2*(y==4).long()
    fg=cls>0
    truth=(5/d['exact'][select].cuda().float()).clamp(.01,1.25)
    residual=(inv[:-1,0]-truth).abs()
    geo=residual.mean()+masked(residual,fg)
    labels=d['instances'][select].cuda().long()
    vec=x.new_tensor([[0.,0.]]+[[a[0],a[3]] for a in r['cars']])
    motion=masked((v[:-1].permute(0,2,3,1)-vec[labels]).abs().mean(-1),labels>0)
    probs=1-logits.softmax(1)[:,0]
    p=probs[:-1]
    ce=F.cross_entropy(logits[:-1],cls,weight=x.new_tensor([1.,1.8,2.2]))
    dice=1-2*(p*fg).sum()/(p.sum()+fg.sum()).clamp_min(1)
    pos,asphalt,hood=road[1]
    q=probs[-1].clamp(.00001,.99999)
    road_loss=-masked(q.log(),pos)-.6*masked((1-q).log(),asphalt)-.4*masked((1-q).log(),hood)
    loss=ce+.65*dice+3.5*geo+.065*motion+.12*road_loss
    return loss,torch.stack([loss,dice,geo,motion,road_loss]).detach()


def train():
    torch.manual_seed(661)
    net=front(True)
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.001,fused=True)
    pool=dataset('train')
    random.Random(4564).shuffle(pool)
    rr=realset('train')
    random.Random(885).shuffle(rr)
    roads=[real(r) for r in rr]
    val=dataset('val')
    held=[real(r) for r in realset('val')]
    print('training',len(pool),len(rr),'validation',len(val),len(held))
    best=1e8
    start=time.monotonic()
    with (OUT/'front.jsonl').open('w') as log:
        for i,r in enumerate(pool,1):
            j=(i-1)%len(rr)
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.00032*(1-.9*i/len(pool))
            loss,_=objective(net,r,roads[j])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            row=dict(step=i,id=r['id'],road=rr[j]['id'],loss=loss.item())
            if i%512==0:
                with torch.no_grad():
                    net.eval()
                    scores=torch.stack([objective(net,t,held[b%len(held)])[1] for b,t in enumerate(val)]).mean(0).tolist()
                    net.train()
                print('validation',i,scores)
                row['validation']=dict(zip(('score','dice_loss','depth','motion','road'),scores))
                if scores[0]<best:
                    best=scores[0]
                    save_file({k:w.contiguous() for k,w in net.state_dict().items()},OUT/'front.safetensors',
                              metadata=dict(step=str(i),score=str(best)))
            log.write(json.dumps(row)+'\n')
            if i%100==0 or i in (1,10,len(pool)):
                print(i,row['id'],round(loss.item(),5),round(time.monotonic()-start,1))
                log.flush()
    print('complete')


if __name__=='__main__':train()
